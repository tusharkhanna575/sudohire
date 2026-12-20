"""AWS Lambda entry point for the API: API Gateway (REST, v1 events) -> Mangum -> FastAPI.

Handler string in infra/template.yaml: ``lambda_handler.handler``.

The app is imported once per cold start, outside the handler, so warm
invocations pay nothing. Configuration comes from the function's environment
variables only: the API holds no secrets (it verifies Firebase ID tokens with
Google's public keys and Google access tokens with Google's tokeninfo).

Mangum turns the API Gateway event into an ASGI request and back. Binary
bodies (multipart uploads, registered as a binary media type on the API)
arrive base64-encoded and Mangum decodes them. Lifespan events are off: the
app has no startup or shutdown hooks.
"""

from mangum import Mangum

from main import app

handler = Mangum(app, lifespan="off")
