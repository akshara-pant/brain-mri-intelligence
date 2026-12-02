"""Local web app: upload a scan, enter the report details, get the analysis and a PDF report.

    python -m src.app.server                    # then open http://127.0.0.1:8000

Everything runs on this computer. Scans and patient details are kept in memory only while a case is open (cleared by "New scan" or after
one hour) and are never written to disk; the only file written is the list of random patient IDs already issued.
The page is plain HTML/CSS/JS in src/app/static (no build step).

API (used by the page):  GET /api/status | POST /api/jobs | GET /api/jobs/{id} | GET /api/jobs/{id}/img/{name}.png | GET /api/jobs/{id}/report.pdf | DELETE /api/jobs/{id}
"""
from __future__ import annotations

import argparse
import io
import re
import threading
import time
import traceback
import uuid
import webbrowser
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

STATIC = Path(__file__).resolve().parent / "static"
MAX_BYTES = 15 * 1024 * 1024
TTL_SECONDS = 3600
MAX_JOBS = 20
GENDERS = ("Male", "Female", "Other")
NAME_OK = re.compile(r"^[A-Za-z\u00C0-\u024F\u0900-\u097F][A-Za-z\u00C0-\u024F\u0900-\u097F .'\-]{1,79}$")


class Engine:
    """Loads the models once and serialises inference (the models are not thread-safe)."""

    def __init__(self):
        self.pipe, self.error, self.lock = None, None, threading.Lock()

    def load(self) -> None:
        try:
            from src.inference.pipeline import Pipeline
            self.pipe = Pipeline()
        except Exception as exc:                       # shown on the page instead of a blank screen
            self.error = f"{type(exc).__name__}: {exc}"
            traceback.print_exc()

    @property
    def ready(self) -> bool:
        return self.pipe is not None

    def analyse(self, data: bytes):
        from src.inference.assessment import assess
        with self.lock:
            return assess(self.pipe, io.BytesIO(data))

    def config(self) -> tuple[dict, dict]:
        return getattr(self.pipe, "cal", {}), getattr(self.pipe, "seg_cfg", {})

    def narrate(self, a):
        from src.inference.narrative import build_narrative
        return build_narrative(a)


def validate_patient(name: str, age: str, gender: str, consent: str) -> tuple[dict, list]:
    errors = []
    name = re.sub(r"\s+", " ", (name or "").strip())
    if not NAME_OK.match(name):
        errors.append("Enter the patient's full name (letters only, 2-80 characters).")
    try:
        years = int(str(age).strip())
        if not 0 <= years <= 120:
            raise ValueError
    except ValueError:
        years = None
        errors.append("Enter an age between 0 and 120.")
    if gender not in GENDERS:
        errors.append("Select a gender.")
    if str(consent).lower() not in ("true", "on", "1", "yes"):
        errors.append("Please tick the acknowledgement.")
    return {"name": name, "age": years, "gender": gender}, errors


def result_payload(job_id: str, a, engine, alert_texts) -> dict:
    from src.app.learn import learn
    from src.inference.assessment import NAMES, pct
    from src.inference.narrative import outline_word
    cal, seg_cfg = engine.config()
    image = lambda name: f"/api/jobs/{job_id}/img/{name}.png"
    return {
        "label": a.label, "name": NAMES[a.label], "tumour": a.tumour,
        "confidence": pct(a.confidence), "class_level": a.class_level, "class_low": a.class_low,
        "seg_state": a.seg_state, "seg_pct": pct(a.seg_certainty) if a.seg_certainty is not None else None, "seg_level": a.seg_level, "seg_low": a.seg_low,
        "area_pct": f"{100 * a.area_fraction:.1f}%" if a.seg_state == "marked" else None, "outline": outline_word(a) if a.seg_state == "marked" else None,
        "peak_pct": pct(a.peak) if a.peak is not None else None,
        "alerts": [{"title": t, "text": x} for t, x in alert_texts(a)],
        "warnings": [w["message"] for w in a.warnings if isinstance(w, dict) and w.get("message")],
        "seconds": round(a.seconds, 1),
        "learn": learn(a, cal, seg_cfg),
    }


def create_app(engine: Engine | None = None, new_id=None) -> FastAPI:
    """engine/new_id can be replaced in tests; defaults are the real models and the real ID registry."""
    from src.inference.report import alert_texts, build_pdf, new_patient_id
    engine = engine or Engine()
    new_id = new_id or new_patient_id
    jobs: dict[str, dict] = {}
    jobs_lock = threading.Lock()
    app = FastAPI(title="Brain MRI Intelligence", docs_url=None, redoc_url=None)

    @app.middleware("http")
    async def no_cache(request, call_next):             # the browser must always load the current page scripts after an update
        response = await call_next(request)
        if request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    def purge() -> None:
        now = time.time()
        with jobs_lock:
            for key in [k for k, j in jobs.items() if now - j["created"] > TTL_SECONDS]:
                jobs.pop(key, None)
            while len(jobs) > MAX_JOBS:
                jobs.pop(min(jobs, key=lambda k: jobs[k]["created"]), None)

    def work(job_id: str, data: bytes) -> None:
        job = jobs.get(job_id)
        if job is None:
            return
        try:
            job["stage"] = "analysing"
            a = engine.analyse(data)
            if a.status != "ok":
                job.update(stage="error", kind="not_suitable", error=" ".join(e["message"] for e in a.errors) or "This image cannot be analysed.")
                return
            from src.app.layers import layers
            job["assessment"], job["images"] = a, layers(a)
            from src.inference.report_images import render_panels
            for index, png in enumerate(render_panels(a), 1):
                job["images"][f"fig{index}"] = png
            job["result"] = result_payload(job_id, a, engine, alert_texts)
            job["stage"] = "writing"
            narrative = engine.narrate(a)
            job["narrative"] = {"findings": narrative.findings, "impression": narrative.impression, "conclusion": narrative.conclusion,
                                "analysis": narrative.analysis}
            job["pdf"] = build_pdf(a, job["patient"], narrative)
            job["stage"] = "done"
        except Exception as exc:
            traceback.print_exc()
            job.update(stage="error", kind="failed", error=f"Something went wrong while analysing this scan ({type(exc).__name__}). Please try again.")

    @app.get("/api/status")
    def status():
        return {"ready": engine.ready, "error": engine.error}

    @app.post("/api/jobs")
    async def create_job(scan: UploadFile = File(...), name: str = Form(""), age: str = Form(""), gender: str = Form(""), consent: str = Form("")):
        if not engine.ready:
            raise HTTPException(503, "The models are still loading. Please wait a moment and try again.")
        patient, errors = validate_patient(name, age, gender, consent)
        data = await scan.read(MAX_BYTES + 1)
        if not data:
            errors.append("Choose a scan image to upload.")
        elif len(data) > MAX_BYTES:
            errors.append("The image is larger than 15 MB.")
        if errors:
            return JSONResponse({"errors": errors}, status_code=422)
        purge()
        patient["patient_id"] = new_id()
        job_id = uuid.uuid4().hex
        jobs[job_id] = {"created": time.time(), "stage": "queued", "patient": patient, "images": {}, "pdf": None, "result": None, "narrative": None}
        threading.Thread(target=work, args=(job_id, data), daemon=True).start()
        return {"id": job_id}

    def get_job(job_id: str) -> dict:
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "This case is no longer available. Please upload the scan again.")
        return job

    @app.get("/api/jobs/{job_id}")
    def job_status(job_id: str):
        job = get_job(job_id)
        p = job["patient"]
        return {"id": job_id, "stage": job["stage"], "error": job.get("error"), "kind": job.get("kind"),
                "patient": {**p, "date": time.strftime("%d-%m-%Y")}, "result": job["result"], "narrative": job["narrative"],
                "images": {name: f"/api/jobs/{job_id}/img/{name}.png" for name in job["images"]}, "elapsed": round(time.time() - job["created"], 1)}

    @app.get("/api/jobs/{job_id}/img/{name}.png")
    def job_image(job_id: str, name: str):
        png = get_job(job_id)["images"].get(name)
        if png is None:
            raise HTTPException(404, "No such image.")
        return Response(png, media_type="image/png", headers={"Cache-Control": "no-store"})

    @app.get("/api/jobs/{job_id}/report.pdf")
    def job_pdf(job_id: str):
        job = get_job(job_id)
        if not job["pdf"]:
            raise HTTPException(409, "The report is not ready yet.")
        return Response(job["pdf"], media_type="application/pdf",
                        headers={"Content-Disposition": f'attachment; filename="report_{job["patient"]["patient_id"]}.pdf"', "Cache-Control": "no-store"})

    @app.delete("/api/jobs/{job_id}")
    def job_delete(job_id: str):
        jobs.pop(job_id, None)
        return {"deleted": True}

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-store"})

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    app.state.engine = engine
    return app


def main() -> None:
    import uvicorn
    parser = argparse.ArgumentParser(description="Run the Brain MRI Intelligence web app")
    parser.add_argument("--host", default="127.0.0.1", help="keep 127.0.0.1 so the app is reachable only from this computer")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    engine = Engine()
    threading.Thread(target=engine.load, daemon=True).start()          # the page opens at once and shows "loading models"
    app = create_app(engine)
    url = f"http://{args.host}:{args.port}"
    if not args.no_browser:
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    print(f"Brain MRI Intelligence is running at {url}  (press Ctrl+C to stop)")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
