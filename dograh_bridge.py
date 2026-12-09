"""Dograh SDK integration bridge for the Pixalified AI Voice Receptionist.

Builds a typed ReactFlowDTO-compatible voice receptionist workflow using
`dograh_sdk` (GlobalNode -> StartCall -> AgentNodes -> Webhook -> EndCall),
probes the local Dograh stack (API :8000 / Studio UI :3010), and syncs the
workflow to Dograh when an API key is configured.
"""
from __future__ import annotations

import json
import os
from typing import Any

import httpx

BASE = os.path.dirname(os.path.abspath(__file__))
DOGRAH_API_URL = os.environ.get("DOGRAH_API_URL", "http://127.0.0.1:8000").rstrip("/")
DOGRAH_UI_URL = os.environ.get("DOGRAH_UI_URL", "http://127.0.0.1:3010").rstrip("/")
WORKFLOW_CACHE_FILE = os.path.join(BASE, "dograh_workflow.json")


def build_receptionist_workflow_dict(business: dict[str, Any]) -> dict[str, Any]:
    """Return a Dograh ReactFlowDTO-compatible workflow definition for the business."""
    name = business.get("name") or "Pixalified"
    tagline = business.get("tagline") or "a VelocitiQ Technologies venture"
    services = business.get("services") or ["websites", "automation", "CRM"]
    services_str = ", ".join(str(s) for s in services) if isinstance(services, (list, tuple)) else str(services)
    hours = business.get("hours") or "Mon-Sat 09:00-19:00 IST"
    owner_phone = business.get("owner_phone") or "the owner callback desk"

    nodes = [
        {
            "id": "1",
            "type": "globalNode",
            "position": {"x": 80.0, "y": 40.0},
            "data": {
                "name": "Maya Reception Persona",
                "prompt": (
                    f"You are Maya, AI receptionist for {name} ({services_str} — {tagline}). "
                    f"Opening hours: {hours}. Reply in under 35 words, warm and conversational. "
                    "Never invent prices or phone numbers; copy caller details verbatim."
                ),
            },
        },
        {
            "id": "2",
            "type": "startCall",
            "position": {"x": 80.0, "y": 210.0},
            "data": {
                "name": "Reception Greeting",
                "greeting_type": "text",
                "greeting": f"Hello! Thank you for calling {name}. I'm Maya. How can I help you today?",
                "allow_greeting_interrupt": True,
                "allow_interrupt": True,
                "add_global_prompt": True,
                "prompt": "Greet the caller warmly, ask how you can help, and identify their intent.",
            },
        },
        {
            "id": "3",
            "type": "agentNode",
            "position": {"x": 380.0, "y": 120.0},
            "data": {
                "name": "Lead Capture",
                "allow_interrupt": True,
                "add_global_prompt": True,
                "extraction_enabled": True,
                "extraction_prompt": "Extract caller name, 10-digit Indian mobile number, and service interest.",
                "extraction_variables": [
                    {"name": "caller_name", "type": "string", "prompt": "Caller full name"},
                    {"name": "caller_phone", "type": "string", "prompt": "10-digit Indian mobile number"},
                    {"name": "interest", "type": "string", "prompt": "Requested service or product"},
                ],
                "prompt": "Ask for the caller's name, 10-digit mobile number, and project requirement.",
            },
        },
        {
            "id": "4",
            "type": "agentNode",
            "position": {"x": 380.0, "y": 310.0},
            "data": {
                "name": "Appointment Booking",
                "allow_interrupt": True,
                "add_global_prompt": True,
                "extraction_enabled": True,
                "extraction_prompt": "Extract caller name, 10-digit phone, preferred date/time, and topic.",
                "extraction_variables": [
                    {"name": "caller_name", "type": "string", "prompt": "Caller full name"},
                    {"name": "caller_phone", "type": "string", "prompt": "10-digit Indian mobile number"},
                    {"name": "when", "type": "string", "prompt": "Requested appointment date and time"},
                    {"name": "topic", "type": "string", "prompt": "Meeting topic"},
                ],
                "prompt": "Confirm a future date and time slot, caller name, and 10-digit mobile number.",
            },
        },
        {
            "id": "5",
            "type": "agentNode",
            "position": {"x": 380.0, "y": 490.0},
            "data": {
                "name": "Owner Handoff",
                "allow_interrupt": True,
                "add_global_prompt": True,
                "prompt": f"Acknowledge the urgency and flag an owner callback ({owner_phone}).",
            },
        },
        {
            "id": "6",
            "type": "webhook",
            "position": {"x": 700.0, "y": 210.0},
            "data": {
                "name": "Receptionist Desk Sync",
                "enabled": True,
                "http_method": "POST",
                "endpoint_url": "http://host.docker.internal:8765/api/dograh/webhook",
            },
        },
        {
            "id": "7",
            "type": "endCall",
            "position": {"x": 960.0, "y": 210.0},
            "data": {
                "name": "Warm Closing",
                "add_global_prompt": False,
                "prompt": f"Confirm next steps and thank the caller for reaching out to {name}.",
            },
        },
    ]

    edges = [
        {"id": "2-3", "source": "2", "target": "3", "data": {"label": "inquiry", "condition": "Caller asks about services, pricing, or websites."}},
        {"id": "2-4", "source": "2", "target": "4", "data": {"label": "schedule", "condition": "Caller wants to book or schedule an appointment."}},
        {"id": "2-5", "source": "2", "target": "5", "data": {"label": "human", "condition": "Caller asks to speak to the owner or a human."}},
        {"id": "3-7", "source": "3", "target": "7", "data": {"label": "captured", "condition": "Name and valid phone captured."}},
        {"id": "4-7", "source": "4", "target": "7", "data": {"label": "booked", "condition": "Future slot and phone confirmed."}},
        {"id": "5-7", "source": "5", "target": "7", "data": {"label": "flagged", "condition": "Owner callback flagged."}},
    ]

    return {
        "name": f"{name} — Maya Voice Receptionist",
        "description": f"Dograh voice workflow for {name} ({services_str})",
        "nodes": nodes,
        "edges": edges,
        "viewport": {"x": 0, "y": 0, "zoom": 1},
    }


def save_local_workflow(business: dict[str, Any]) -> dict[str, Any]:
    wf = build_receptionist_workflow_dict(business)
    with open(WORKFLOW_CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(wf, f, indent=2)
    return wf


def probe_dograh() -> dict[str, Any]:
    """Check whether Dograh API, UI, and dograh_sdk are available."""
    sdk_ok = False
    sdk_version = None
    try:
        import dograh_sdk  # noqa: F401
        sdk_ok = True
        try:
            from importlib.metadata import version
            sdk_version = version("dograh-sdk")
        except Exception:
            sdk_version = "installed"
    except ImportError:
        pass

    api_ok = False
    node_types_count = 0
    for path in ("/api/v1/health", "/api/v1/node-types"):
        try:
            r = httpx.get(f"{DOGRAH_API_URL}{path}", timeout=0.6)
            if r.status_code < 500:
                api_ok = True
                if path.endswith("node-types") and r.status_code == 200:
                    data = r.json()
                    node_types_count = len(data.get("node_types", []))
        except Exception:
            pass

    ui_ok = False
    try:
        r = httpx.get(DOGRAH_UI_URL, timeout=0.6, follow_redirects=True)
        ui_ok = r.status_code < 500
    except Exception:
        pass

    return {
        "sdk_installed": sdk_ok,
        "sdk_version": sdk_version,
        "api_url": DOGRAH_API_URL,
        "ui_url": DOGRAH_UI_URL,
        "api_reachable": api_ok,
        "ui_reachable": ui_ok,
        "node_types_count": node_types_count,
        "api_key_configured": bool(os.environ.get("DOGRAH_API_KEY")),
    }


def sync_workflow_to_dograh(business: dict[str, Any], api_key: str | None = None, workflow_id: int | None = None) -> dict[str, Any]:
    """Build with `dograh_sdk.Workflow` (validated against live Dograh node-types) and push."""
    from dograh_sdk import DograhClient, Workflow
    from dograh_sdk._generated_models import CreateWorkflowRequest

    token = (api_key or os.environ.get("DOGRAH_API_KEY") or os.environ.get("DOGRAH_JWT") or "").strip()
    if not token:
        email = os.environ.get("DOGRAH_EMAIL", "").strip()
        password = os.environ.get("DOGRAH_PASSWORD", "").strip()
        if email and password:
            try:
                r = httpx.post(
                    f"{DOGRAH_API_URL}/api/v1/auth/login",
                    json={"email": email, "password": password},
                    timeout=8.0,
                )
                if r.status_code == 200:
                    token = r.json().get("token", "")
            except Exception:
                pass
    if not token:
        raise ValueError(
            "DOGRAH_API_KEY (or DOGRAH_EMAIL + DOGRAH_PASSWORD) env var is required to push workflows."
        )

    local_wf = save_local_workflow(business)
    name = business.get("name") or "Pixalified"
    tagline = business.get("tagline") or "a VelocitiQ Technologies venture"
    services = business.get("services") or ["websites", "automation", "CRM"]
    services_str = ", ".join(str(s) for s in services) if isinstance(services, (list, tuple)) else str(services)
    hours = business.get("hours") or "Mon-Sat 09:00-19:00 IST"
    owner_phone = business.get("owner_phone") or "the owner callback desk"

    with DograhClient(base_url=DOGRAH_API_URL, api_key=None if token.startswith("eyJ") else token, timeout=15.0) as client:
        if token.startswith("eyJ"):
            client._http.headers["Authorization"] = f"Bearer {token}"

        wf = Workflow(client=client, name=local_wf["name"], description=local_wf["description"])
        wf.add(
            type="globalNode",
            position=(80, 40),
            name="Maya Reception Persona",
            prompt=(
                f"You are Maya, AI receptionist for {name} ({services_str} — {tagline}). "
                f"Opening hours: {hours}. Reply in under 35 words, warm and conversational. "
                "Never invent prices or phone numbers."
            ),
        )
        start = wf.add(
            type="startCall",
            position=(80, 210),
            name="Reception Greeting",
            greeting_type="text",
            greeting=f"Hello! Thank you for calling {name}. I'm Maya. How can I help you today?",
            allow_greeting_interrupt=True,
            allow_interrupt=True,
            prompt="Greet the caller warmly and identify whether they want info, booking, or the owner.",
        )
        lead = wf.add(
            type="agentNode",
            position=(380, 120),
            name="Lead Capture",
            prompt="Ask for the caller's name, 10-digit mobile number, and project requirement.",
            extraction_enabled=True,
            extraction_prompt="Extract caller name, 10-digit Indian mobile number, and service interest.",
            extraction_variables=[
                {"name": "caller_name", "type": "string", "prompt": "Caller full name"},
                {"name": "caller_phone", "type": "string", "prompt": "10-digit Indian mobile number"},
                {"name": "interest", "type": "string", "prompt": "Requested service"},
            ],
        )
        appt = wf.add(
            type="agentNode",
            position=(380, 310),
            name="Appointment Booking",
            prompt="Confirm a future date and time slot, caller name, and 10-digit mobile number.",
            extraction_enabled=True,
            extraction_prompt="Extract caller name, 10-digit mobile number, date/time, and topic.",
            extraction_variables=[
                {"name": "caller_name", "type": "string", "prompt": "Caller full name"},
                {"name": "caller_phone", "type": "string", "prompt": "10-digit Indian mobile number"},
                {"name": "when", "type": "string", "prompt": "Appointment date/time"},
                {"name": "topic", "type": "string", "prompt": "Topic"},
            ],
        )
        handoff = wf.add(
            type="agentNode",
            position=(380, 490),
            name="Owner Handoff",
            prompt=f"Acknowledge urgency and flag an owner callback ({owner_phone}).",
        )
        hook = wf.add(
            type="webhook",
            position=(700, 210),
            name="Receptionist Desk Sync",
            enabled=True,
            http_method="POST",
            endpoint_url="http://host.docker.internal:8765/api/dograh/webhook",
        )
        end = wf.add(
            type="endCall",
            position=(960, 210),
            name="Warm Closing",
            prompt=f"Confirm next steps and thank the caller for reaching out to {name}.",
        )

        wf.edge(start, lead, label="inquiry", condition="Caller asks about services, pricing, or websites.")
        wf.edge(start, appt, label="schedule", condition="Caller wants to book or schedule an appointment.")
        wf.edge(start, handoff, label="human", condition="Caller asks to speak to the owner or a human.")
        wf.edge(lead, end, label="captured", condition="Name and valid phone captured.")
        wf.edge(appt, end, label="booked", condition="Future slot and phone confirmed.")
        wf.edge(handoff, end, label="flagged", condition="Owner callback flagged.")

        if workflow_id is None:
            existing = client.list_workflows()
            match = next((w for w in existing if w.name == wf.name), None)
            if match is not None:
                workflow_id = match.id

        if workflow_id is not None:
            saved = client.save_workflow(workflow_id=workflow_id, workflow=wf)
        else:
            saved = client.create_workflow(
                body=CreateWorkflowRequest(
                    name=wf.name,
                    workflow_definition=wf.to_json(),
                )
            )
        return {
            "ok": True,
            "workflow_id": saved.id,
            "name": saved.name,
            "studio_url": f"{DOGRAH_UI_URL}/workflow/{saved.id}",
        }
