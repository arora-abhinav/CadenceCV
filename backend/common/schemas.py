#What the frontend sends with an upload. The profile keys are exactly what reference_values.compare_to_reference
#reads, and pain/weekly_km_change_pct are what sample_rag_system.build_findings reads, so the intake dict built
#from this goes straight into the rag pipeline without any renaming
from typing import Literal

from pydantic import BaseModel, Field

ALLOWED_CONTENT_TYPES = ("video/mp4", "video/quicktime")


class Profile(BaseModel):
    sex: Literal["male", "female"]
    age: int = Field(ge=10, le=100)
    height_m: float = Field(gt=1.0, lt=2.5)
    mass_kg: float = Field(gt=25, lt=250)
    #the STATED treadmill speed. distance cant come off a treadmill video, so this drives stride length etc.
    speed_kmh: float = Field(gt=3, lt=30)


class Pain(BaseModel):
    location: str = Field(max_length=64, examples=["knee_anterior"])
    side: Literal["left", "right", "both"]
    duration: str = Field(max_length=64, examples=["3 weeks"])
    aggravated_by: str = Field(default="unknown", max_length=128)


class JobCreate(BaseModel):
    filename: str = Field(max_length=255)
    content_type: Literal[ALLOWED_CONTENT_TYPES]
    size_bytes: int = Field(gt=0)
    #analyse_video scales vertical oscillation cm by this
    shin_length_m: float = Field(gt=0.2, lt=0.7)
    profile: Profile
    pain: Pain | None = None
    weekly_km_change_pct: float | None = None

    def intake(self) -> dict:
        #the dict the rag pipeline wants, same shape as INTAKE in sample_rag_system.py
        return {
            "profile": self.profile.model_dump(),
            "pain": self.pain.model_dump() if self.pain else None,
            "weekly_km_change_pct": self.weekly_km_change_pct,
            "shin_length_m": self.shin_length_m,
        }


class JobCreated(BaseModel):
    job_id: str
    upload_url: str
    #the browser has to send exactly these headers on the PUT or the signature wont match
    upload_headers: dict[str, str]
    expires_in_s: int


class JobStatus(BaseModel):
    job_id: str
    status: str
    created_at: str | None = None
    finished_at: str | None = None
    duration_s: float | None = None
    error: str | None = None
    metrics: dict | None = None
    reference_report: dict | None = None
    report: str | None = None
