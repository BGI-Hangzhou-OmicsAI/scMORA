"""Small, read-only examples for the public scMORA REST API."""
from __future__ import annotations

import argparse
import json
import os
from typing import Any

import requests

DEFAULT_BASE_URL = "https://www.scmora.cn"


def _get(base_url: str, route: str, **params: Any) -> Any:
    response = requests.get(base_url.rstrip("/") + route, params=params or None, timeout=60)
    response.raise_for_status()
    return response.json()


def get_openapi(base_url: str = DEFAULT_BASE_URL) -> dict[str, Any]:
    return _get(base_url, "/openapi.json")


def get_summary(base_url: str = DEFAULT_BASE_URL) -> dict[str, Any]:
    return _get(base_url, "/api/summary")


def list_libraries(base_url: str = DEFAULT_BASE_URL, **filters: Any) -> dict[str, Any]:
    return _get(base_url, "/api/libraries", **filters)


def get_library_overview(analysis_id: str, base_url: str = DEFAULT_BASE_URL) -> dict[str, Any]:
    return _get(base_url, f"/api/libraries/{analysis_id}/overview")


def query(route: str, *, base_url: str = DEFAULT_BASE_URL, **params: Any) -> Any:
    """Call a documented read-only JSON route, for example ``/api/filters``."""
    if not route.startswith("/"):
        route = "/" + route
    return _get(base_url, route, **params)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=os.environ.get("SCMORA_API_BASE", DEFAULT_BASE_URL))
    parser.add_argument("--analysis-id")
    parser.add_argument("--route", default="/api/summary")
    parser.add_argument("--param", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()
    params = dict(item.split("=", 1) for item in args.param)
    if args.analysis_id:
        result = get_library_overview(args.analysis_id, args.base_url)
    else:
        result = query(args.route, base_url=args.base_url, **params)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
