from fastapi import Depends, FastAPI

from api.dependencies import get_current_user
from api.routes.analysis import router as analysis_router
from api.routes.auth import router as google_oauth_router
from api.routes.health import router as health_router
from api.routes.job_description import router as jd_router
from api.routes.providers import router as providers_router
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

# Public: load balancers and uptime checks call it without a token.
app.include_router(health_router, prefix=settings.api_v1_prefix)

# Everything else needs a verified Firebase ID token. Protecting at router
# level means a new route on these routers cannot be left open by accident.
_authenticated = [Depends(get_current_user)]
for router in (resume_router, jd_router, analysis_router, google_oauth_router, providers_router):
    app.include_router(router, prefix=settings.api_v1_prefix, dependencies=_authenticated)
