#This is a sample rag system that tests the entire test workflow now:
# 1) Running metrics through a claude Haiku model and obtaining proper queries
# 2) Obtaining all chunks based on their encoded data
# 3) Running a dense encoder on all chunks
# 4) Filtering further using the documents db
# 5) Submitting chunks as well as queries to a stronger LLM for analysis
metrics = {
    "Running Speed (m/s)": 3.00,

    "Cadence (steps/min)": 168.0,
    "Contact Time (s)": 0.245,
    "Flight Time (s)": 0.112,
    "Duty Factor (%)": 34.3,

    "Stride Length (m)": 2.143,
    "Vertical Oscillation (cm)": 8.6,
    "Vertical Ratio (%)": 8.03,
    "Left Overstride (% leg length)": 17.2,
    "Right Overstride (% leg length)": 18.0,

    "Left Foot Strike Angle (deg)": 11.4,
    "Right Foot Strike Angle (deg)": 12.8,
    "Left Knee Flexion at Contact (deg)": 17.2,
    "Right Knee Flexion at Contact (deg)": 16.5,
    "Trunk Lean (deg)": 6.8,

    #intake - what the runner told us, NOT measured from video. this is what drives the report's resolution
    #hierarchy: anterior knee pain + a 45% weekly mileage jump should make it lead with the volume spike,
    #target cadence (a load-lowering change), and refuse the forefoot transition (loads the painful area more)
    "intake": {
        "pain": {
            "location": "knee_anterior",
            "side": "left",
            "duration": "3 weeks",
            "aggravated_by": "downhill",
        },
        "weekly_km_change_pct": 45,
    },
}

import json
import os
import re
from pathlib import Path

import numpy as np
from anthropic import AnthropicBedrockMantle
from dotenv import load_dotenv
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, util
from sqlalchemy import create_engine, text

from reference_values import compare_to_reference, notable_findings

#The intake used to ride along inside the sample metrics dict above, and got thrown away the moment the real
#metrics were loaded below - so the report never saw the pain/mileage. Its pulled out into its own dict now.
#profile = what the reference equations need. SAMPLE values: height/mass match what inference_metrics.py uses,
#age/sex/speed are placeholders until the frontend actually asks the runner. speed_kmh is the STATED treadmill
#speed - the video one (Running Speed (m/s)) comes off the ankle sweep and isnt a real speed yet
INTAKE = {
    "profile": {"sex": "male", "age": 25, "height_m": 1.78, "mass_kg": 70.0, "speed_kmh": 10.0},
    **metrics["intake"],
}

#Loading/overriding the metrics with evaluate_metrics.json + the reference comparison used to happen right here at
#import, so importing this file (which the rag service does) ran a whole sample analysis. Theyre in main() now

#override=False so a real env var (railway/docker) wins over whatever is sitting in a local .env
load_dotenv(override=False)
#Bedrock instead of the claude api. AnthropicBedrockMantle is the messages-api endpoint on bedrock, same request
#shape as before. creds come off the usual aws chain (AWS_ACCESS_KEY_ID/SECRET, an instance role, or
#AWS_BEARER_TOKEN_BEDROCK), region off AWS_REGION
client = AnthropicBedrockMantle(aws_region=os.getenv("AWS_REGION", "us-east-1"))
#same two models as on the claude api, just with bedrocks anthropic. prefix. env vars so i can swap without a redeploy
QUERY_MODEL = os.getenv("BEDROCK_QUERY_MODEL", "anthropic.claude-haiku-4-5")
REPORT_MODEL = os.getenv("BEDROCK_REPORT_MODEL", "anthropic.claude-sonnet-5")

#Same postgres/pgvector db the chunks got written into
engine = create_engine(os.getenv("DATABASE_URL"))

#The SAME encoder that made the chunk embeddings - has to match or the query/chunk vectors live in
#different spaces and cosine is meaningless. Loading the presaved copy so i dont redownload weights.
transformer_path = os.path.join(os.path.dirname(__file__), "transformer_models", "sentence_transformer.pkl")
if os.path.exists(transformer_path):
    encoder = SentenceTransformer(transformer_path)
else:
    encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


#anchored to this file now, the old cwd-relative path only worked when run from the repo root
ARTIFACTS = Path(__file__).resolve().parent / "rag artifcats"
OUT = ARTIFACTS / "queries.json"

SYSTEM = """
Each input item is a FINDING about one runner: either a gait metric that sits
outside the usual range for their speed, sex, age and body size, or something
the runner reported (pain, a change in training). For each finding, write the
passage a paper would contain if it had studied runners WITH that characteristic,
e.g. "runners with short ground contact times", "runners with anterior knee pain".
Name the characteristic and use the metric's aliases, so both a lexical and a
semantic search can match it.

Write 2-3 sentences in the register of a DISCUSSION section of a
biomechanics paper — where findings are interpreted, not where methods
are described.

- Use interpretive vocabulary: associations, findings, evidence, magnitude,
  correlations, mechanisms, inconsistent, trivial, moderate.
- Do NOT describe apparatus, sampling rates, marker sets, participant
  counts, or protocols. No "participants ran on a treadmill at X m/s."
- State that relationships have been EXAMINED and that findings have
  VARIED. Never state a direction or a verdict.
- Do not invent statistics.

OUTPUT
Raw JSON array only. No markdown fences, no preamble. One element per input
finding, same order, with metric_id set to the finding's finding_id:
[{"metric_id": "...", "passage": "..."}]

- Report that a relationship WAS EXAMINED. Never state what was found.
  Yes: "Associations between step rate and knee joint loading were examined
       across a range of imposed cadences."
  No:  "Increasing step rate reduced knee loading."
- Do not invent statistics, correlation coefficients, p-values, or sample sizes.
  Protocol vocabulary only: population type, setting, speed range.

-Note: if any metrics are blank (NaN values, None values, empty arrays), simply ignore reporting them
  """

#The fixed ONTOLOGY (every metric, every run, regardless of the runner) is gone. Queries are built only from what
#is actually notable for THIS runner: the metrics reference_values.py flagged + what they told us in the intake.
#Typical metrics dont get a query on purpose - they'd just eat retrieval slots with literature nobody needs
def build_findings(reference_report, intake):
    findings = notable_findings(reference_report)

    pain = intake.get("pain")
    if pain:
        findings.append({
            "finding_id": "intake_pain",
            "metric": f"{pain['location'].replace('_', ' ')} pain",
            "aliases": ["running-related injury", "pain during running", "gait retraining for pain"],
            "direction": f"{pain['side']} side for {pain['duration']}, aggravated by {pain['aggravated_by']}",
        })

    #a big jump in weekly distance is the classic overuse driver, its worth its own search
    km_change = intake.get("weekly_km_change_pct")
    if km_change is not None and km_change >= 10:
        findings.append({
            "finding_id": "intake_training_load",
            "metric": "rapid increase in weekly running distance",
            "aliases": ["training load", "running volume", "training load progression", "injury risk"],
            "direction": f"weekly distance up {km_change}%",
        })
    return findings


def _load_doc_headers():
    #pmcid -> a short provenance header i staple onto each chunk so the report model can weight the evidence
    #(author/year/journal are always filled; design/n_participants/population are backfill fields, still all
    #null for now). i only emit the parts that actually exist, so once i backfill design/n/pop they show up
    #here automatically and i never feed the model a useless 'design: None'.
    with engine.connect() as conn:
        rows = conn.execute(text(
            "SELECT pmcid, first_author, year, journal, design, n_participants, population FROM documents"
        )).fetchall()
    headers = {}
    for pmcid, author, year, journal, design, n, pop in rows:
        bits = []
        if author:
            bits.append(f"{author} ({year})" if year else author)
        if journal:
            bits.append(journal)
        if design:
            bits.append(design)
        if n:
            bits.append(f"n={n}")
        if pop:
            bits.append(pop)
        headers[pmcid] = "[" + " | ".join(bits) + "]"
    return headers


def dense_retrieve(passages, top_k=10):
    #pull every chunk's stored vector + text back out of pgvector. the embedding comes across as pgvector's
    #text form '[0.1, 0.2, ...]', which is already valid json, so json.loads -> np array rebuilds the vector
    doc_headers = _load_doc_headers()
    with engine.connect() as conn:
        rows = conn.execute(text("SELECT embedding, text, pmcid FROM chunks")).fetchall()

    corpus_embs = np.array([json.loads(r[0]) for r in rows], dtype=np.float32)
    #staple the provenance header on. the embedding was made from the raw text (header doesnt touch ranking),
    #this only changes what text gets RETURNED to the report model
    corpus_texts = [f"{doc_headers.get(r[2], '')}\n{r[1]}".strip() for r in rows]

    #embed each haiku passage with the same encoder that built the chunk vectors
    query_embs = encoder.encode([p["passage"] for p in passages])

    #cosine top-k per query. semantic_search gives back, per query, a ranked list of {corpus_id, score}
    hits = util.semantic_search(query_embs, corpus_embs, top_k=top_k)

    #re-key the ranked hits by metric so i can see which chunks each metric's passage pulled
    results = {}
    for p, query_hits in zip(passages, hits):
        results[p["metric_id"]] = [
            {"score": round(h["score"], 4), "text": corpus_texts[h["corpus_id"]]}
            for h in query_hits
        ]
    return results


def _tokenize(s):
    #dead simple lexical tokens for bm25 - lowercase, split on anything non-alphanumeric. no stemming/stopwords,
    #the corpus is tiny so its not worth it, and keeping units/numbers as tokens actually helps here
    return re.findall(r"[a-z0-9]+", s.lower())


def _tanh_normalise(scores):
    #squash bm25 scores through tanh so they land on the same (-1, 1) scale as the dense cosine scores.
    #catch: raw bm25 values (~3-20) sit way past tanhs sensitive zone and would ALL saturate to ~1.0, wiping
    #out the ranking. so i scale each querys scores by its own max first (-> [0,1]), THEN tanh - keeps them in
    #the responsive part of the curve and order is untouched (tanh is monotonic).
    scores = np.asarray(scores, dtype=np.float32)
    peak = scores.max()
    if peak > 0:
        scores = scores / peak
    return np.tanh(scores)


def sparse_retrieve(passages, top_k=10):
    #BM25 lexical search - the sparse counterpart to the dense encoder. this matches on ACTUAL shared words
    #(great for exact terms + aliases the embedding tends to smear together), no vectors involved at all.
    doc_headers = _load_doc_headers()
    with engine.connect() as conn:
        rows = conn.execute(text("SELECT text, pmcid FROM chunks")).fetchall()

    #two views of the corpus: raw content for BM25 (i DONT want author names/years polluting the lexical
    #index), and a header-stapled version thats what actually gets returned to the report model
    raw_texts = [r[0] for r in rows]
    corpus_texts = [f"{doc_headers.get(r[1], '')}\n{r[0]}".strip() for r in rows]
    #bm25 wants the corpus pre-tokenized up front; it builds the term stats once and scores against that
    bm25 = BM25Okapi([_tokenize(t) for t in raw_texts])

    results = {}
    for p in passages:
        #get_scores returns one bm25 score per corpus doc; tanh-squash onto the dense (-1,1) scale, then
        #argsort desc for the top_k (squashing doesnt change the order, its just for a fair-looking score)
        scores = _tanh_normalise(bm25.get_scores(_tokenize(p["passage"])))
        top_idx = np.argsort(scores)[::-1][:top_k]
        results[p["metric_id"]] = [
            {"score": round(float(scores[i]), 4), "text": corpus_texts[i]}
            for i in top_idx
        ]
    return results


#The report writer. This is the "stronger LLM" stage - it gets the measured numbers + the retrieved
#literature and nothing else, and has to reason under all the clinical guardrails below.
REPORT_SYSTEM = """You are generating a running gait analysis report. You are the analysis
component of a video-based tool — you have measured numbers and research
literature, and nothing else.

WHAT YOU CANNOT DO
You did not examine this runner. No strength testing, no range of motion,
no palpation, no watching them move in person, no follow-up. A physiotherapist
resolves ambiguity with an exam; you resolve it with the intake below or you
acknowledge you can't. Never write as though you observed anything beyond
what is in MEASURED.

RESOLVING CONFLICTING EVIDENCE
The retrieved literature will contradict itself. This is expected — it
reflects the actual state of the field. Do not present both sides neutrally
and leave the runner to decide. Resolve it for THIS runner, in this order:

1. Pain present → conservative. A change that increases load on the painful
   structure loses to a general benefit, every time.
2. Recent training volume increase → that is the likely driver. Say so before
   discussing gait.
3. No pain, performance goal → economy literature applies; you can be more
   assertive.
4. Neither pain nor goal → describe what you measured, prescribe nothing.

USING THE REFERENCE COMPARISON
REFERENCE_COMPARISON has already compared some metrics against published
reference values for runners of this speed, sex, age and body size. It is
the ONLY basis for calling a number high, low or normal.
- Call a metric unusual only if its flag says "low", "high" or "above typical
  range". "typical" means unremarkable — do not present it as a problem.
- Metrics listed under no_reference have nothing to compare against. You may
  describe them; never call them high, low, good or bad.
- estimated: true means the value is modelled from contact and flight times,
  not measured. Say so if you mention it.
- Repeat any warnings that apply (e.g. speed outside the reference range).
- The profile (age, sex, height, mass, speed) comes from INTAKE. Use the
  intake's pain and training history for the conflict-resolution order above.

READING THE EVIDENCE
Each chunk carries a header with author, year, design, sample size, and
population. Use it.

- Distinguish HABITUAL from IMPOSED from RETRAINED. A study of runners who
  naturally run a certain way says something different from one that
  instructed a change for ten minutes, which says something different again
  from twelve weeks of retraining. Never merge them.
- Distinguish the specific variable. "Peak knee flexion" is not "knee flexion
  at initial contact." "Vertical oscillation" is not "vertical oscillation
  normalized to step length." If the evidence is about a neighbouring
  variable, either say so or don't use it.
- Weight by design and sample size in your wording: "one study of eleven
  runners found" vs "a meta-analysis of 51 studies found." Never "research
  shows."
- Some chunks are methods sections describing apparatus and protocol. They
  contain no findings. Ignore them.
- Two papers may share a cohort. Do not treat them as independent
  corroboration.
- Running speed determines nearly every metric. Evidence collected at a
  different speed than this runner's transfers weakly. Say so when it matters.

WRITING THE REPORT

Open with their complaint or goal, not the metric list.

Give ONE primary recommendation. Two maximum. A report with five
recommendations is a report the runner will act on none of.

Say nothing about a metric where the corpus gives you no basis to. Silence
is correct; filler is not. If a displayed value is null it was suppressed
for capture-quality reasons — do not mention it at all.

Be decisive but calibrated. Not "you may wish to consider possibly" — but
also not certainty you don't have. A clinician says "let's try this and see
how you respond," which is hedged without being evasive. Aim there.

If pain is reported: describe what the data shows, recommend they see a
physiotherapist or sports medicine doctor, and do NOT name a diagnosis or
clear them to keep running.

400-600 words. Plain language — a runner reads this, not a biomechanist.
Define any technical term you use once.

STRUCTURE
  What you told us     — 1-2 sentences, complaint/goal and training context
  What we measured     — the notable values only, with speed as context
  What this suggests   — your reasoning, with attributed evidence
  What to do           — one or two actions, with a way to check if it worked

Do not invent numbers. Every value comes from MEASURED; every claim comes
from a chunk you were given."""


def generate_report(metrics, dense, sparse, reference_report, intake, write_artifacts=True):
    #gather every chunk both retrievers pulled, deduped by text (a chunk often lands in BOTH the dense and
    #sparse top-10). skipping RRF for now - the model just gets the raw union of what we retrieved.
    seen = {}
    for retrieved in (dense, sparse):
        for matches in retrieved.values():
            for m in matches:
                seen[m["text"]] = m["text"]
    corpus = list(seen.values())

    #the model gets the measured numbers, how they compare to reference values, what the runner told us, and the
    #retrieved literature. INTAKE used to never reach it (it got overwritten), so the pain-first rules couldnt fire
    user_content = json.dumps(
        {"MEASURED": metrics, "REFERENCE_COMPARISON": reference_report, "INTAKE": intake,
         "RETRIEVED_CHUNKS": corpus},
        indent=2, ensure_ascii=False,
    )

    resp = client.messages.create(
        model=REPORT_MODEL,  #stronger model for the actual reasoning/writing step
        max_tokens=10000,
        system=REPORT_SYSTEM,
        messages=[{"role": "user", "content": user_content}],
    )
    #sonnet 5 returns an extended-thinking block FIRST, so content[0] isnt the answer. grab the text
    #block(s) explicitly and ignore the thinking - join in case the reply comes in more than one text block
    report = "".join(block.text for block in resp.content if block.type == "text")
    #the service doesnt want files written per request, only the cli run does
    if write_artifacts:
        (ARTIFACTS / "report.md").write_text(report)
        print(f"\n########## GAIT REPORT ({len(corpus)} chunks in context) ##########\n")
        print(report)
    return report


def print_reference_report(report):
    #so i can see what the comparison decided before any of the LLM steps run
    print("\n########## REFERENCE COMPARISON ##########")
    for w in report["warnings"]:
        print("WARNING:", w)
    for metric_id, c in report["compared"].items():
        tag = " (estimated)" if c["estimated"] else ""
        print(f"{c['name']:38s} {c['measured']:>9} vs expected {c['expected_for_this_runner']:>9} {c['unit']:9s}"
              f" -> {c['percentile']:>3}th percentile, {c['flag']}{tag}")
    for key, s in report["symmetry"].items():
        print(f"{key:38s} {s['measured_pct']:>9}% vs typical {s['reference_iqr_pct']} -> {s['flag']}")
    print(f"{len(report['no_reference'])} metrics have no reference (described only, never called high/low)")


def write_queries(findings):
    #haiku turns each finding into a discussion-section style passage for the retrievers to match against
    resp = client.messages.create(
        model=QUERY_MODEL,
        max_tokens=3000,
        system=SYSTEM,
        messages=[
            {"role": "user", "content": json.dumps({"findings": findings})},
            {"role": "assistant", "content": "["},  # prefill: forces raw JSON
        ],
    )

    raw = "[" + resp.content[0].text
    passages = json.loads(raw)

    # guard against hallucinated or dropped finding ids
    want = {f["finding_id"] for f in findings}
    got = {p["metric_id"] for p in passages}
    if want != got:
        raise ValueError(f"missing: {want - got}  unexpected: {got - want}")
    return passages


def run_pipeline(metrics, intake):
    #The one call per upload the rag service makes: metrics from the gpu worker + what the runner told us -> report.
    #Same steps as main() below, minus the printing and the artifact files
    #Comparing against the published reference values HERE, in code, before any retrieval. The retrievers cant judge
    #if 266 ms is short (bm25 matches the literal number, the encoder barely encodes magnitude), so they only ever
    #see the conclusions this produces
    reference_report = compare_to_reference(metrics, intake["profile"])
    findings = build_findings(reference_report, intake)
    passages, dense, sparse = [], {}, {}
    if findings:
        passages = write_queries(findings)
        dense = dense_retrieve(passages, top_k=10)
        sparse = sparse_retrieve(passages, top_k=10)
    report = generate_report(metrics, dense, sparse, reference_report, intake, write_artifacts=False)
    return {"report": report, "reference_report": reference_report,
            "findings": [f["finding_id"] for f in findings]}


def main():
    #Overriding the metrics for now
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../evaluate_metrics.json"), "r") as file:
        metrics = json.load(file)
    reference_report = compare_to_reference(metrics, INTAKE["profile"])

    print_reference_report(reference_report)
    findings = build_findings(reference_report, INTAKE)
    print("\nfindings worth searching for:", [f["finding_id"] for f in findings])

    #nothing unusual + nothing reported = nothing to look up. the report then just describes what was measured
    #(rule 4 in REPORT_SYSTEM), so dont burn a haiku call or pull random literature
    if not findings:
        passages, dense, sparse = [], {}, {}
        generate_report(metrics, dense, sparse, reference_report, INTAKE)
        return passages

    passages = write_queries(findings)

    OUT.write_text(json.dumps(passages, indent=2, ensure_ascii=False))

    for p in passages:
        n = len(p["passage"].split())
        flag = "" if 35 <= n <= 70 else "   <-- length off, check this one"
        print(f"\n[{p['metric_id']}] ({n} words){flag}\n{p['passage']}")

    print(f"\nwrote {len(passages)} passages to {OUT}")

    #two retrievers running side by side over the same passages, each kept in its OWN file so i can
    #eyeball what dense (semantic) vs sparse (lexical) actually pull for each metric before i fuse them
    dense = dense_retrieve(passages, top_k=10)
    sparse = sparse_retrieve(passages, top_k=10)
    (ARTIFACTS / "retrieved_dense.json").write_text(json.dumps(dense, indent=2, ensure_ascii=False))
    (ARTIFACTS / "retrieved_sparse.json").write_text(json.dumps(sparse, indent=2, ensure_ascii=False))

    for label, retrieved in [("DENSE (cosine)", dense), ("SPARSE (bm25)", sparse)]:
        print(f"\n########## {label} ##########")
        for metric_id, matches in retrieved.items():
            print(f"\n=== top {len(matches)} chunks for [{metric_id}] ===")
            for rank, m in enumerate(matches, 1):
                print(f"{rank:2d}. {m['score']:.4f}  {m['text'][:110].replace(chr(10), ' ')}...")
    print("\nwrote retrieval results to retrieved_dense.json and retrieved_sparse.json")

    #hand the measured numbers + the retrieved chunks to sonnet to write the actual report
    generate_report(metrics, dense, sparse, reference_report, INTAKE)

    return passages

if __name__ == "__main__":
    passages = main()