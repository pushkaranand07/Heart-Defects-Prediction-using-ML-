from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.core.config import APP_TITLE, APP_DESCRIPTION, APP_VERSION
from app.api.v1 import assessment, patients, fhir, guidelines

app = FastAPI(
    title=APP_TITLE,
    description=APP_DESCRIPTION,
    version=APP_VERSION,
    docs_url="/docs",
    redoc_url="/redoc"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # For local development and React frontend
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount API routers
app.include_router(assessment.router, prefix="/api/v1", tags=["Assessment & Model Laboratory"])
app.include_router(patients.router, prefix="/api/v1", tags=["Patients & Longitudinal History"])
app.include_router(fhir.router, prefix="/api/v1/fhir", tags=["HL7/FHIR Interoperability"])
app.include_router(guidelines.router, prefix="/api/v1/guidelines", tags=["Clinical Guidelines & Evidence"])

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "service": APP_TITLE,
        "version": APP_VERSION,
        "system": "Cardiovascular Clinical Decision Support Platform"
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
