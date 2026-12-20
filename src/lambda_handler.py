"""AWS Lambda entry point for the API: API Gateway (REST, v1 events) -> Mangum -> FastAPI.

Handler string in infra/template.yaml: ``lambda_handler.handler``.

Order matters: secrets are loaded from SSM into the environment first, and
only then is the FastAPI app imported, because importing main builds the
cached Settings object. Both happen once per cold start, outside the
handler, so warm invocations pay nothing.

Mangum turns the API Gateway event into an ASGI request and back. Binary
bodies (multipart uploads, registered as a binary media type on the API)
arrive base64-encoded and Mangum decodes them. Lifespan events are off: the
app has no startup or shutdown hooks.
"""

from mangum import Mangum

from core.secrets import load_ssm_secrets

load_ssm_secrets()

# Must come after the secrets are in the environment.
from main import app  # pylint: disable=wrong-import-position

handler = Mangum(app, lifespan="off")
