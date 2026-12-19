from fastapi import FastAPI

from api.routes.analysis import router as analysis_router
from api.routes.health import router as health_router
from api.routes.job_description import router as jd_router
from api.routes.resume import router as resume_router
from core.config import get_settings
from core.exceptions import register_exception_handlers
from core.logging import setup_logging

setup_logging()
settings = get_settings()

app = FastAPI(
    title=settings.app_name,
    description="AI-powered resume intelligence platform",
    version=settings.app_version,
    debug=settings.debug,
)

register_exception_handlers(app)

app.include_router(health_router, prefix=settings.api_v1_prefix)
app.include_router(resume_router, prefix=settings.api_v1_prefix)
app.include_router(jd_router, prefix=settings.api_v1_prefix)
app.include_router(analysis_router, prefix=settings.api_v1_prefix)
