"""Write the API's OpenAPI schema to web/openapi.json (the web client's types are generated from
it; CI fails if either file is stale)."""

import json
import sys
from pathlib import Path

from clpg.config import Settings
from clpg.service.app import create_app

out = Path(sys.argv[1] if len(sys.argv) > 1 else "web/openapi.json")
schema = create_app(Settings(database_url="postgresql+asyncpg://unused/unused")).openapi()
out.write_text(json.dumps(schema, indent=2, sort_keys=True) + "\n")
print(f"wrote {out}")
