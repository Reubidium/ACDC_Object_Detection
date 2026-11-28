"""Upload data/ACDC_BDD_FULL_YOLO to Azure ML as a folder data asset (Option B, no Azure CLI).

Usage (from the repo root, with .venv active):
    python -u azure/upload_data.py
    python -u azure/upload_data.py --device-code          # print a URL; open it in Chrome yourself
    python -u azure/upload_data.py --browser chrome      # prefer Google Chrome for the login window

The upload is about 19 GB and can take a while.
"""

from __future__ import annotations

import argparse
import os
import webbrowser
from pathlib import Path

from azure.ai.ml import MLClient
from azure.ai.ml.constants import AssetTypes
from azure.ai.ml.entities import Data
from azure.identity import DeviceCodeCredential, InteractiveBrowserCredential

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PATH = PROJECT_ROOT / "data" / "ACDC_BDD_FULL_YOLO"
DEFAULT_SUBSCRIPTION = "5ea85d4b-b53a-4a04-acf3-4cd1c9415034"
# Filled in after login once we know which directory owns this subscription.
DEFAULT_TENANT = None
DEFAULT_LOGIN_HINT = "azuretesting72@gmail.com"
DEFAULT_RESOURCE_GROUP = "my-ml-project"
DEFAULT_WORKSPACE = "my-ml-workspace"
DEFAULT_NAME = "acdc-bdd-full-yolo"

CHROME_CANDIDATES = (
    Path(os.environ.get("PROGRAMFILES", r"C:\Program Files")) / "Google/Chrome/Application/chrome.exe",
    Path(os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)")) / "Google/Chrome/Application/chrome.exe",
    Path(os.environ.get("LOCALAPPDATA", "")) / "Google/Chrome/Application/chrome.exe",
)


def prefer_chrome():
    """Make Python's webbrowser module open Google Chrome when possible."""
    for path in CHROME_CANDIDATES:
        if path.is_file():
            webbrowser.register("chrome", None, webbrowser.BackgroundBrowser(str(path)), preferred=True)
            os.environ["BROWSER"] = str(path)
            return path
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", default=DEFAULT_WORKSPACE, help="Azure ML workspace name.")
    parser.add_argument("--resource-group", default=DEFAULT_RESOURCE_GROUP)
    parser.add_argument("--subscription", default=DEFAULT_SUBSCRIPTION)
    parser.add_argument(
        "--tenant",
        default=DEFAULT_TENANT,
        help="Azure AD tenant ID that owns the subscription (required for VS Enterprise).",
    )
    parser.add_argument(
        "--login-hint",
        default=DEFAULT_LOGIN_HINT,
        help="Email to prefer on the Microsoft login page.",
    )
    parser.add_argument("--path", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--name", default=DEFAULT_NAME)
    parser.add_argument("--version", default="1")
    parser.add_argument(
        "--device-code",
        action="store_true",
        help="Print a login URL/code instead of auto-opening a browser (open the URL in Chrome).",
    )
    parser.add_argument(
        "--browser",
        choices=("chrome", "default"),
        default="chrome",
        help="Browser for interactive login (default: chrome if installed).",
    )
    args = parser.parse_args()

    data_path = args.path.resolve()
    two_stage = all((data_path / stage / 'ACDC.yaml').is_file() for stage in ('BDD', 'ACDC'))
    if not (data_path / "ACDC.yaml").is_file() and not two_stage:
        raise SystemExit(f"Missing dataset YAMLs under {data_path}. Export the dataset first.")

    def log(message):
        print(message, flush=True)

    if args.device_code:
        log("Device-code login: copy the URL into Chrome when prompted, then enter the code.")
        log(f"Sign in as {args.login_hint} (tenant {args.tenant}).")
        credential = DeviceCodeCredential(
            tenant_id=args.tenant,
            timeout=300,
            additionally_allowed_tenants=["*"],
        )
    else:
        if args.browser == "chrome":
            chrome = prefer_chrome()
            if chrome:
                log(f"Opening Microsoft login in Chrome ({chrome})…")
            else:
                log("Chrome not found; using the Windows default browser…")
        else:
            log("Opening Microsoft login in the Windows default browser…")
        log(f"Sign in as {args.login_hint} (tenant {args.tenant}).")
        credential = InteractiveBrowserCredential(
            tenant_id=args.tenant,
            login_hint=args.login_hint,
            additionally_allowed_tenants=["*"],
        )

    client = MLClient(
        credential=credential,
        subscription_id=args.subscription,
        resource_group_name=args.resource_group,
        workspace_name=args.workspace,
    )
    workspace = client.workspaces.get(args.workspace)
    log(f"Workspace: {workspace.name} ({workspace.location})")

    asset = Data(
        path=str(data_path),
        type=AssetTypes.URI_FOLDER,
        name=args.name,
        version=args.version,
        description=("BDD-to-ACDC two-stage datasets" if two_stage else "ACDC + BDD detection export"),
    )
    log(f"Uploading {data_path} as data asset {args.name}:{args.version}…")
    created = client.data.create_or_update(asset)
    log(f"Done: azureml:{created.name}:{created.version}")
    log(f"Path reference for job.yml: azureml:{created.name}@latest")


if __name__ == "__main__":
    main()
