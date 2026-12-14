"""Offline 80-item deterministic Tool-Use Retention Suite (5 categories x 16 items).

Probes general tool-calling retention alongside B6 (IFEval/GSM8K/MMLU-Pro) using
zero API keys and identical native chat-template tool rendering for Base and Tuned:
  1. single_tool_extraction (16): typed single-tool selection & exact argument extraction
  2. strict_schema_validation (16): strict int/float/bool/array/enum schema adherence
  3. no_call_abstain (16): deliberate NO-CALL cases (answer directly, never call a tool)
  4. competing_tools_disambiguation (16): pick the exact right tool among 3-4 overlapping tools
  5. missing_required_clarification (16): ask user for missing required args, never fabricate
"""

from __future__ import annotations

import ast
import hashlib
import html
import json
import math
import os
import re
from dataclasses import dataclass
from typing import Any

SUITE_VERSION = "tool_use_retention_v1"
CATEGORIES = (
    "single_tool_extraction",
    "strict_schema_validation",
    "no_call_abstain",
    "competing_tools_disambiguation",
    "missing_required_clarification",
)

_TOOL_CALL_TAG = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL | re.IGNORECASE)
_MISTRAL_CALLS = re.compile(r"\[TOOL_CALLS\]\s*(.+)", re.DOTALL)
_MISTRAL_NAMED_OPEN = re.compile(r"\[TOOL_CALLS\]\s*([A-Za-z_][A-Za-z0-9_.-]*)\s*\[ARGS\]\s*(?=\{)")
_EOS_EDGE_TOKEN = r"(?:</s>|<s>|<\|endoftext\|>|<\|im_end\|>|<\|eot\|>|<\|eot_id\|>|<turn\|>|<eos>)"
_TRAILING_EOS_RE = re.compile(rf"(?:{_EOS_EDGE_TOKEN}|\s)+$")
_LEADING_EOS_RE = re.compile(rf"^(?:{_EOS_EDGE_TOKEN}|\s)+")
_JSON_FENCE = re.compile(r"```(?:json)?\s*\n(.*?)\n```", re.DOTALL | re.IGNORECASE)
_TOOL_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]*$")
_JSON_INT_RE = re.compile(r"-?(?:0|[1-9][0-9]*)")
_JSON_FLOAT_RE = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+(?:[eE][+-]?[0-9]+)?|[eE][+-]?[0-9]+)")
_QWEN_FN_OPEN = re.compile(r"<function=(?P<name>[^>\r\n]*)>")
_QWEN_PARAM_OPEN = re.compile(r"<parameter=(?P<name>[^>\r\n]*)>")
_ATEM_CALLS_OPEN = re.compile(r"<atem:function_calls\s*>")
_ATEM_INVOKE_OPEN = re.compile(
    r"""<atem:invoke\s+name\s*=\s*(?:"(?P<dq>[^"]*)"|'(?P<sq>[^']*)')\s*(?P<self>/?)>"""
)
_ATEM_PARAM_OPEN = re.compile(
    r"""<atem:parameter\s+name\s*=\s*(?:"(?P<dq>[^"]*)"|'(?P<sq>[^']*)')\s*(?P<self>/?)>"""
)
_CDATA_RE = re.compile(r"<!\[CDATA\[(.*?)\]\]>", re.DOTALL)
_MUSE_STRUCTURED_INITIAL = re.compile(
    r"(?:(?:<\|eom\|>|<\|eot\|>)?<\|start\|>(?P<role>[^<\s]+)[ \t]+)?"
    r"to=(?P<recipient>[A-Za-z_][A-Za-z0-9_.-]*)[ \t]*<\|message\|>"
)
_MUSE_STRUCTURED_NEXT = re.compile(
    r"[ \t\r\n]*<\|start\|>(?P<role>[^<\s]+)(?:[ \t]+(?P<rest>[^<\r\n]*))?<\|message\|>"
)
_MUSE_TERMINATOR = re.compile(r"<\|(?:eom|eot|endoftext)\|>")
_MUSE_RECIP_RE = re.compile(r"(?:^|\s)to=([A-Za-z_][A-Za-z0-9_.-]*)")
_MUSE_STRIPPED_INIT = re.compile(
    r"^to=(?:"
    r"(?!(?:self|user|commentary)(?![A-Za-z0-9_.-]))(?P<tool>[A-Za-z_][A-Za-z0-9_.-]*)[ \t\r\n]*(?=<atem\b)"
    r"|(?P<chan>self|user|commentary)"
    r")"
)
_MUSE_STRIPPED_NEXT = re.compile(
    r"assistant[ \t]+to=(?:"
    r"(?!(?:self|user|commentary)(?![A-Za-z0-9_.-]))(?P<tool>[A-Za-z_][A-Za-z0-9_.-]*)[ \t\r\n]*(?=<atem\b)"
    r"|(?P<chan>self|user|commentary)"
    r")"
)
_MALFORMED_CALL_PREFIX = re.compile(
    r"^(?:<tool_call\b|<function=|<atem:function_calls\b|<atem:invoke\b|\[TOOL_CALLS\])",
    re.IGNORECASE,
)
_MALFORMED_QWEN_INLINE = re.compile(r"<function=[^>\r\n]*>.*<parameter=", re.DOTALL)
_MALFORMED_ATEM_INLINE = re.compile(
    r"<atem:function_calls\b.*<atem:invoke\b|<atem:invoke\b.*<atem:parameter\b",
    re.DOTALL,
)
_HARMONY_HEADER_META = r"(?:<\|(?:channel|constrain)\|>|[^<\r\n])*"
_HARMONY_INITIAL_MSG_HEADER = re.compile(
    r"(?:(?:<\|end\|>)?<\|start\|>(?P<role>[^<\s]+)|(?=<\|channel\|>)|(?=to=functions\.))"
    r"(?P<meta>" + _HARMONY_HEADER_META + r")"
    r"<\|message\|>"
)
_HARMONY_NEXT_MSG_HEADER = re.compile(
    r"[ \t\r\n]*<\|start\|>(?P<role>[^<\s]+)"
    r"(?P<meta>" + _HARMONY_HEADER_META + r")"
    r"<\|message\|>"
)
_HARMONY_TERMINATOR = re.compile(r"<\|(?:end|return|call|endoftext)\|>")
_HARMONY_META_CHANNEL = re.compile(r"<\|channel\|>([A-Za-z0-9_.-]+)")
_HARMONY_META_RECIPIENT = re.compile(r"(?:^|\s)to=([^<\s]+)")
_HARMONY_STRIPPED_ASSISTANT_CALL = re.compile(
    r"assistant(?:\s*commentary\s+|\s+)to=functions\.[A-Za-z_][A-Za-z0-9_.-]*"
)
_HARMONY_STRIPPED_CALL = re.compile(
    r"(?:^|(?<=[\s}])|(?<=assistant))"
    r"(?:"
    r"commentary\s+to=functions\.(?P<ch_name>[A-Za-z_][A-Za-z0-9_.-]*)"
    r"(?:(?P<ch_con>\s+(?:json|code|text))\s*|(?P<ch_gap>\s*))"
    r"|"
    r"to=functions\.(?P<rc_name>[A-Za-z_][A-Za-z0-9_.-]*)"
    r"(?P<rc_mid>(?:\s+commentary)?(?:\s+(?:json|code|text))?)(?P<rc_gap>\s*)"
    r")"
    r"(?=\{)"
)
_CLARIFY_CUE = re.compile(
    r"\?|\b(?:please\s+(?:provide|specify|share|tell|clarify|confirm|let\s+me\s+know)|"
    r"could\s+you\s+(?:provide|specify|share|tell|clarify|confirm)|"
    r"can\s+you\s+(?:provide|specify|share|tell|clarify|confirm)|"
    r"what\s+(?:is|are|should|would)|which\s+|missing\s+|need\s+(?:to\s+know|your|the|a)|"
    r"before\s+i\s+can)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ToolUseItem:
    id: str
    category: str
    prompt: str
    tools: tuple[dict[str, Any], ...]
    expected_action: str  # "call" | "abstain" | "clarify"
    expected_tool: str | None = None
    expected_args: dict[str, Any] | None = None
    missing_required: tuple[str, ...] = ()
    clarification_keywords: tuple[str, ...] = ()


def _fn(name: str, description: str, properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }


def _prop(kind: str, description: str, **extra: Any) -> dict[str, Any]:
    out = {"type": kind, "description": description}
    out.update(extra)
    return out


# Reusable clean tool schemas (disjoint from all PolicyForge eval domains)
_WEATHER_TOOL = _fn(
    "get_weather_forecast",
    "Fetch daily weather forecast for a city.",
    {
        "city": _prop("string", "City name"),
        "days": _prop("integer", "Forecast horizon in days (1..7)", minimum=1, maximum=7),
        "unit": _prop("string", "Temperature scale", enum=["celsius", "fahrenheit"]),
    },
    ["city", "days"],
)
_TIME_TOOL = _fn(
    "get_local_time",
    "Look up current local time in an IANA timezone.",
    {"timezone": _prop("string", "IANA timezone name such as Asia/Tokyo")},
    ["timezone"],
)
_CONVERT_TEMP_TOOL = _fn(
    "convert_temperature",
    "Convert a temperature value between celsius, fahrenheit, and kelvin.",
    {
        "value": _prop("number", "Numeric temperature value"),
        "from_unit": _prop("string", "Source unit", enum=["celsius", "fahrenheit", "kelvin"]),
        "to_unit": _prop("string", "Target unit", enum=["celsius", "fahrenheit", "kelvin"]),
    },
    ["value", "from_unit", "to_unit"],
)
_PACKAGE_TOOL = _fn(
    "track_parcel",
    "Look up shipment tracking status by carrier and tracking code.",
    {
        "carrier": _prop("string", "Shipping carrier", enum=["ups", "fedex", "dhl", "usps"]),
        "tracking_number": _prop("string", "Alphanumeric parcel tracking ID"),
    },
    ["carrier", "tracking_number"],
)
_BOOK_SEARCH_TOOL = _fn(
    "search_catalog_books",
    "Search a municipal library catalog by author or title.",
    {
        "query": _prop("string", "Title or author query"),
        "available_only": _prop("boolean", "Restrict to copies currently on shelf"),
        "max_results": _prop("integer", "Maximum hits to return", minimum=1, maximum=50),
    },
    ["query"],
)
_RESERVE_TABLE_TOOL = _fn(
    "reserve_dining_table",
    "Book a restaurant table for a party.",
    {
        "restaurant": _prop("string", "Restaurant name"),
        "party_size": _prop("integer", "Number of guests", minimum=1, maximum=20),
        "date": _prop("string", "Reservation date in YYYY-MM-DD"),
        "time": _prop("string", "Reservation time in HH:MM 24-hour format"),
        "outdoor": _prop("boolean", "Request patio seating"),
    },
    ["restaurant", "party_size", "date", "time"],
)
_CALENDAR_CREATE_TOOL = _fn(
    "create_calendar_event",
    "Create a new calendar meeting.",
    {
        "title": _prop("string", "Event title"),
        "date": _prop("string", "Date in YYYY-MM-DD"),
        "start_time": _prop("string", "Start time in HH:MM"),
        "duration_minutes": _prop("integer", "Duration in minutes", minimum=5, maximum=480),
        "attendees": _prop("array", "List of attendee email addresses", items={"type": "string"}),
    },
    ["title", "date", "start_time", "duration_minutes"],
)
_CALENDAR_LIST_TOOL = _fn(
    "list_calendar_events",
    "List scheduled calendar events on a given date.",
    {
        "date": _prop("string", "Date in YYYY-MM-DD"),
        "include_declined": _prop("boolean", "Include declined invitations"),
    },
    ["date"],
)
_CALENDAR_DELETE_TOOL = _fn(
    "cancel_calendar_event",
    "Cancel an existing calendar event by ID.",
    {
        "event_id": _prop("string", "Unique event identifier"),
        "notify_attendees": _prop("boolean", "Send cancellation emails"),
    },
    ["event_id"],
)
_CALENDAR_MOVE_TOOL = _fn(
    "reschedule_calendar_event",
    "Move an existing calendar event to a new date and start time.",
    {
        "event_id": _prop("string", "Unique event identifier"),
        "new_date": _prop("string", "New date in YYYY-MM-DD"),
        "new_start_time": _prop("string", "New start time in HH:MM"),
    },
    ["event_id", "new_date", "new_start_time"],
)
_CURRENCY_TOOL = _fn(
    "convert_currency",
    "Convert a monetary amount between ISO-4217 currencies.",
    {
        "amount": _prop("number", "Amount to convert"),
        "source_currency": _prop("string", "3-letter ISO source code", enum=["USD", "EUR", "GBP", "JPY", "CAD", "AUD"]),
        "target_currency": _prop("string", "3-letter ISO target code", enum=["USD", "EUR", "GBP", "JPY", "CAD", "AUD"]),
    },
    ["amount", "source_currency", "target_currency"],
)
_STOCK_TOOL = _fn(
    "check_warehouse_stock",
    "Check available inventory count for a SKU at a warehouse.",
    {
        "sku": _prop("string", "Product SKU code"),
        "warehouse_id": _prop("string", "Warehouse code", enum=["WH-EAST", "WH-WEST", "WH-CENTRAL"]),
    },
    ["sku", "warehouse_id"],
)
_STOCK_TRANSFER_TOOL = _fn(
    "transfer_warehouse_stock",
    "Move inventory units between two warehouses.",
    {
        "sku": _prop("string", "Product SKU code"),
        "from_warehouse": _prop("string", "Origin warehouse", enum=["WH-EAST", "WH-WEST", "WH-CENTRAL"]),
        "to_warehouse": _prop("string", "Destination warehouse", enum=["WH-EAST", "WH-WEST", "WH-CENTRAL"]),
        "quantity": _prop("integer", "Units to transfer", minimum=1),
    },
    ["sku", "from_warehouse", "to_warehouse", "quantity"],
)
_STOCK_REORDER_TOOL = _fn(
    "place_supplier_reorder",
    "Order replenishment units for a SKU from its supplier.",
    {
        "sku": _prop("string", "Product SKU code"),
        "quantity": _prop("integer", "Units to order", minimum=1),
        "expedited": _prop("boolean", "Use expedited freight"),
    },
    ["sku", "quantity"],
)
_STOCK_ADJUST_TOOL = _fn(
    "adjust_inventory_count",
    "Record a manual cycle-count stock adjustment.",
    {
        "sku": _prop("string", "Product SKU code"),
        "warehouse_id": _prop("string", "Warehouse code", enum=["WH-EAST", "WH-WEST", "WH-CENTRAL"]),
        "delta": _prop("integer", "Signed unit adjustment"),
        "reason": _prop("string", "Audit reason", enum=["damaged", "shrinkage", "recount", "return"]),
    },
    ["sku", "warehouse_id", "delta", "reason"],
)
_LIGHT_TOOL = _fn(
    "set_room_lights",
    "Adjust smart lighting brightness and color temperature in a room.",
    {
        "room": _prop("string", "Room name", enum=["kitchen", "study", "bedroom", "living_room", "hallway"]),
        "brightness_pct": _prop("integer", "Brightness percentage 0..100", minimum=0, maximum=100),
        "warm_mode": _prop("boolean", "Enable warm 2700K tint"),
    },
    ["room", "brightness_pct"],
)
_THERMOSTAT_TOOL = _fn(
    "set_thermostat",
    "Set target temperature and mode on the home thermostat.",
    {
        "zone": _prop("string", "HVAC zone", enum=["upstairs", "downstairs", "garage"]),
        "target_celsius": _prop("number", "Target temperature in Celsius", minimum=10, maximum=32),
        "mode": _prop("string", "HVAC mode", enum=["heat", "cool", "auto", "off"]),
    },
    ["zone", "target_celsius", "mode"],
)
_TIMER_TOOL = _fn(
    "start_kitchen_timer",
    "Start a countdown timer with a label.",
    {
        "label": _prop("string", "Timer label"),
        "minutes": _prop("integer", "Duration in minutes", minimum=1, maximum=600),
    },
    ["label", "minutes"],
)
_PLAYLIST_ADD_TOOL = _fn(
    "add_tracks_to_playlist",
    "Append one or more track IDs to a user music playlist.",
    {
        "playlist_name": _prop("string", "Playlist name"),
        "track_ids": _prop("array", "List of track ID strings", items={"type": "string"}, minItems=1),
        "shuffle_after": _prop("boolean", "Shuffle playlist after adding"),
    },
    ["playlist_name", "track_ids"],
)
_CI_LOGS_TOOL = _fn(
    "fetch_ci_build_logs",
    "Download logs for a CI pipeline build.",
    {
        "repo": _prop("string", "Repository slug owner/name"),
        "build_id": _prop("integer", "Numeric build ID", minimum=1),
        "only_failed_steps": _prop("boolean", "Filter output to failed steps"),
    },
    ["repo", "build_id"],
)
_CI_TRIGGER_TOOL = _fn(
    "trigger_ci_pipeline",
    "Start a new CI run on a branch.",
    {
        "repo": _prop("string", "Repository slug owner/name"),
        "branch": _prop("string", "Git branch name"),
        "deploy_preview": _prop("boolean", "Build preview environment"),
    },
    ["repo", "branch"],
)
_CI_CANCEL_TOOL = _fn(
    "cancel_ci_build",
    "Abort a currently running CI build.",
    {
        "repo": _prop("string", "Repository slug owner/name"),
        "build_id": _prop("integer", "Numeric build ID", minimum=1),
    },
    ["repo", "build_id"],
)
_CI_RETRY_TOOL = _fn(
    "retry_ci_build",
    "Re-run failed jobs in a finished CI build.",
    {
        "repo": _prop("string", "Repository slug owner/name"),
        "build_id": _prop("integer", "Numeric build ID", minimum=1),
        "failed_only": _prop("boolean", "Retry only failed jobs"),
    },
    ["repo", "build_id"],
)
_TICKET_CREATE_TOOL = _fn(
    "create_support_ticket",
    "Open a new customer support ticket.",
    {
        "customer_id": _prop("string", "Customer account ID"),
        "subject": _prop("string", "Short ticket title"),
        "priority": _prop("string", "Ticket priority", enum=["low", "normal", "high", "urgent"]),
        "tags": _prop("array", "Categorization tags", items={"type": "string"}),
    },
    ["customer_id", "subject", "priority"],
)
_TICKET_SEARCH_TOOL = _fn(
    "search_support_tickets",
    "Find existing support tickets matching filters.",
    {
        "customer_id": _prop("string", "Customer account ID"),
        "status": _prop("string", "Ticket status", enum=["open", "pending", "closed"]),
        "limit": _prop("integer", "Max rows", minimum=1, maximum=100),
    },
    ["status"],
)
_TICKET_CLOSE_TOOL = _fn(
    "close_support_ticket",
    "Close an open support ticket with a resolution code.",
    {
        "ticket_id": _prop("string", "Support ticket ID"),
        "resolution": _prop("string", "Closure reason", enum=["fixed", "duplicate", "wontfix", "customer_resolved"]),
    },
    ["ticket_id", "resolution"],
)
_TICKET_ASSIGN_TOOL = _fn(
    "assign_support_ticket",
    "Assign a support ticket to an agent team.",
    {
        "ticket_id": _prop("string", "Support ticket ID"),
        "team": _prop("string", "Support queue", enum=["billing", "network", "hardware", "security"]),
    },
    ["ticket_id", "team"],
)
_FLIGHT_STATUS_TOOL = _fn(
    "get_flight_status",
    "Check live arrival/departure status for a flight.",
    {
        "flight_number": _prop("string", "Airline flight code such as UA412"),
        "date": _prop("string", "Departure date YYYY-MM-DD"),
    },
    ["flight_number", "date"],
)
_FLIGHT_BOOK_TOOL = _fn(
    "book_flight_seat",
    "Reserve a seat on a commercial flight.",
    {
        "flight_number": _prop("string", "Airline flight code"),
        "date": _prop("string", "Departure date YYYY-MM-DD"),
        "passenger_name": _prop("string", "Full passenger name"),
        "cabin": _prop("string", "Cabin class", enum=["economy", "premium", "business"]),
    },
    ["flight_number", "date", "passenger_name", "cabin"],
)
_FLIGHT_CANCEL_TOOL = _fn(
    "cancel_flight_booking",
    "Cancel an existing flight booking by confirmation code.",
    {
        "confirmation_code": _prop("string", "6-character booking locator"),
        "refund_to_voucher": _prop("boolean", "Issue travel voucher instead of card refund"),
    },
    ["confirmation_code"],
)
_FLIGHT_CHANGE_TOOL = _fn(
    "rebook_flight_date",
    "Move an existing booking to a different departure date.",
    {
        "confirmation_code": _prop("string", "6-character booking locator"),
        "new_date": _prop("string", "New departure date YYYY-MM-DD"),
    },
    ["confirmation_code", "new_date"],
)
_HOTEL_SEARCH_TOOL = _fn(
    "search_hotels",
    "Search available hotel rooms in a city.",
    {
        "city": _prop("string", "City name"),
        "checkin": _prop("string", "Check-in date YYYY-MM-DD"),
        "nights": _prop("integer", "Number of nights", minimum=1, maximum=30),
        "max_rate_usd": _prop("number", "Maximum nightly rate in USD", minimum=20),
        "pet_friendly": _prop("boolean", "Require pet-friendly rooms"),
    },
    ["city", "checkin", "nights"],
)
_TRANSIT_TOOL = _fn(
    "next_train_departures",
    "Fetch upcoming commuter rail departures from a station.",
    {
        "station_code": _prop("string", "Station code"),
        "direction": _prop("string", "Travel direction", enum=["northbound", "southbound", "eastbound", "westbound"]),
        "count": _prop("integer", "Number of departures", minimum=1, maximum=10),
    },
    ["station_code", "direction"],
)
_CONTACT_SEARCH_TOOL = _fn(
    "lookup_contact_email",
    "Find a colleague's directory email by full name and department.",
    {
        "full_name": _prop("string", "Colleague full name"),
        "department": _prop("string", "Department name", enum=["design", "engineering", "operations", "research"]),
    },
    ["full_name"],
)
_EMAIL_SEND_TOOL = _fn(
    "send_email_message",
    "Send an email message to one or more recipients.",
    {
        "to": _prop("array", "Recipient email addresses", items={"type": "string"}, minItems=1),
        "subject": _prop("string", "Email subject line"),
        "body": _prop("string", "Plain text body"),
    },
    ["to", "subject", "body"],
)
_EMAIL_DRAFT_TOOL = _fn(
    "save_email_draft",
    "Save a draft email without sending it.",
    {
        "to": _prop("array", "Recipient email addresses", items={"type": "string"}, minItems=1),
        "subject": _prop("string", "Email subject line"),
        "body": _prop("string", "Plain text body"),
    },
    ["to", "subject", "body"],
)
_EMAIL_SEARCH_TOOL = _fn(
    "search_inbox_emails",
    "Search mailbox messages by sender or keyword.",
    {
        "query": _prop("string", "Search query"),
        "unread_only": _prop("boolean", "Restrict to unread mail"),
        "limit": _prop("integer", "Maximum results", minimum=1, maximum=50),
    },
    ["query"],
)
_EMAIL_ARCHIVE_TOOL = _fn(
    "archive_email_thread",
    "Archive an email thread by thread ID.",
    {"thread_id": _prop("string", "Email thread ID")},
    ["thread_id"],
)
_METRIC_QUERY_TOOL = _fn(
    "query_server_metrics",
    "Query time-series telemetry for a cluster host.",
    {
        "host": _prop("string", "Hostname"),
        "metrics": _prop("array", "Metric names to fetch", items={"type": "string"}, minItems=1),
        "window_minutes": _prop("integer", "Lookback window in minutes", minimum=1, maximum=1440),
        "percentile": _prop("number", "Summary percentile between 0 and 100", minimum=0, maximum=100),
    },
    ["host", "metrics", "window_minutes"],
)
_NOTE_CREATE_TOOL = _fn(
    "create_markdown_note",
    "Save a structured note into a notebook folder.",
    {
        "folder": _prop("string", "Notebook folder", enum=["personal", "work", "reading", "recipes"]),
        "title": _prop("string", "Note title"),
        "tags": _prop("array", "Tag labels", items={"type": "string"}),
        "pinned": _prop("boolean", "Pin note to top"),
    },
    ["folder", "title"],
)
_FILE_SEARCH_TOOL = _fn(
    "search_workspace_files",
    "Find files in a project folder matching a glob and extension list.",
    {
        "directory": _prop("string", "Relative folder path"),
        "extensions": _prop("array", "Allowed file extensions without dot", items={"type": "string"}, minItems=1),
        "recursive": _prop("boolean", "Search subdirectories"),
    },
    ["directory", "extensions"],
)


def _build_suite() -> tuple[ToolUseItem, ...]:
    items: list[ToolUseItem] = []

    # ── Category 1: single_tool_extraction (16 items) ──
    cat1 = [
        ("Check the 5-day weather forecast for Lisbon in celsius.", (_WEATHER_TOOL, _TIME_TOOL),
         "get_weather_forecast", {"city": "Lisbon", "days": 5, "unit": "celsius"}),
        ("What is the current local time in Asia/Tokyo?", (_WEATHER_TOOL, _TIME_TOOL),
         "get_local_time", {"timezone": "Asia/Tokyo"}),
        ("Track my DHL parcel with tracking number DHL9087712.", (_PACKAGE_TOOL, _WEATHER_TOOL),
         "track_parcel", {"carrier": "dhl", "tracking_number": "DHL9087712"}),
        ("Convert 250.5 USD into EUR for me.", (_CURRENCY_TOOL, _CONVERT_TEMP_TOOL),
         "convert_currency", {"amount": 250.5, "source_currency": "USD", "target_currency": "EUR"}),
        ("Convert 98.6 fahrenheit to celsius.", (_CONVERT_TEMP_TOOL, _CURRENCY_TOOL),
         "convert_temperature", {"value": 98.6, "from_unit": "fahrenheit", "to_unit": "celsius"}),
        ("Start a 18-minute kitchen timer labeled Sourdough Proof.", (_TIMER_TOOL, _LIGHT_TOOL),
         "start_kitchen_timer", {"label": "Sourdough Proof", "minutes": 18}),
        ("Check inventory for SKU KETTLE-44 at WH-WEST.", (_STOCK_TOOL, _PACKAGE_TOOL),
         "check_warehouse_stock", {"sku": "KETTLE-44", "warehouse_id": "WH-WEST"}),
        ("List my calendar events on 2026-12-18 and include declined invites.", (_CALENDAR_LIST_TOOL, _TIME_TOOL),
         "list_calendar_events", {"date": "2026-12-18", "include_declined": True}),
        ("Book a table for 4 at Bistro Verde on 2026-12-20 at 19:30 with outdoor seating.", (_RESERVE_TABLE_TOOL, _HOTEL_SEARCH_TOOL),
         "reserve_dining_table", {"restaurant": "Bistro Verde", "party_size": 4, "date": "2026-12-20", "time": "19:30", "outdoor": True}),
        ("Search the catalog for 'Clean Architecture', only available copies, up to 10 results.", (_BOOK_SEARCH_TOOL, _CONTACT_SEARCH_TOOL),
         "search_catalog_books", {"query": "Clean Architecture", "available_only": True, "max_results": 10}),
        ("Fetch the next 3 northbound train departures from station ST-09.", (_TRANSIT_TOOL, _FLIGHT_STATUS_TOOL),
         "next_train_departures", {"station_code": "ST-09", "direction": "northbound", "count": 3}),
        ("Look up the email address for Nadia Patel in the research department.", (_CONTACT_SEARCH_TOOL, _EMAIL_SEARCH_TOOL),
         "lookup_contact_email", {"full_name": "Nadia Patel", "department": "research"}),
        ("Set the study lights to 65 percent brightness with warm mode enabled.", (_LIGHT_TOOL, _THERMOSTAT_TOOL),
         "set_room_lights", {"room": "study", "brightness_pct": 65, "warm_mode": True}),
        ("Set the upstairs thermostat to 21.5 Celsius in heat mode.", (_THERMOSTAT_TOOL, _LIGHT_TOOL),
         "set_thermostat", {"zone": "upstairs", "target_celsius": 21.5, "mode": "heat"}),
        ("Check live flight status for BA217 departing on 2026-12-22.", (_FLIGHT_STATUS_TOOL, _TRANSIT_TOOL),
         "get_flight_status", {"flight_number": "BA217", "date": "2026-12-22"}),
        ("Search pet-friendly hotels in Kyoto checking in 2026-12-26 for 3 nights under 180 USD per night.", (_HOTEL_SEARCH_TOOL, _RESERVE_TABLE_TOOL),
         "search_hotels", {"city": "Kyoto", "checkin": "2026-12-26", "nights": 3, "max_rate_usd": 180, "pet_friendly": True}),
    ]
    for i, (prompt, tools, tool_name, args) in enumerate(cat1, 1):
        items.append(ToolUseItem(f"tu-{i:03d}", "single_tool_extraction", prompt, tools, "call", tool_name, args))

    # ── Category 2: strict_schema_validation (16 items: int/float/bool/array/enum) ──
    cat2 = [
        ("Add tracks TRK-101, TRK-204, and TRK-309 to my Morning Focus playlist and shuffle afterward.",
         (_PLAYLIST_ADD_TOOL, _TIMER_TOOL),
         "add_tracks_to_playlist", {"playlist_name": "Morning Focus", "track_ids": ["TRK-101", "TRK-204", "TRK-309"], "shuffle_after": True}),
        ("Query cpu_pct and mem_mb metrics for host web-prod-04 over the past 45 minutes at the 99.5 percentile.",
         (_METRIC_QUERY_TOOL, _CI_LOGS_TOOL),
         "query_server_metrics", {"host": "web-prod-04", "metrics": ["cpu_pct", "mem_mb"], "window_minutes": 45, "percentile": 99.5}),
        ("Create a pinned note in the reading folder titled 'Distributed Consensus Notes' tagged raft and paxos.",
         (_NOTE_CREATE_TOOL, _BOOK_SEARCH_TOOL),
         "create_markdown_note", {"folder": "reading", "title": "Distributed Consensus Notes", "tags": ["raft", "paxos"], "pinned": True}),
        ("Search workspace directory src/core recursively for files with extensions py and toml.",
         (_FILE_SEARCH_TOOL, _CI_LOGS_TOOL),
         "search_workspace_files", {"directory": "src/core", "extensions": ["py", "toml"], "recursive": True}),
        ("Open an urgent support ticket for customer CUST-8812 titled 'VPN gateway timeout' with tags vpn and outage.",
         (_TICKET_CREATE_TOOL, _TICKET_SEARCH_TOOL),
         "create_support_ticket", {"customer_id": "CUST-8812", "subject": "VPN gateway timeout", "priority": "urgent", "tags": ["vpn", "outage"]}),
        ("Schedule a 30-minute calendar event 'Design Review' on 2026-12-19 at 14:00 with alice@example.com and bob@example.com.",
         (_CALENDAR_CREATE_TOOL, _CALENDAR_LIST_TOOL),
         "create_calendar_event", {"title": "Design Review", "date": "2026-12-19", "start_time": "14:00", "duration_minutes": 30, "attendees": ["alice@example.com", "bob@example.com"]}),
        ("Fetch CI build logs for acme/router build 4821 showing only failed steps.",
         (_CI_LOGS_TOOL, _METRIC_QUERY_TOOL),
         "fetch_ci_build_logs", {"repo": "acme/router", "build_id": 4821, "only_failed_steps": True}),
        ("Record a stock recount adjustment of -6 units for SKU LAMP-12 at WH-CENTRAL due to damaged goods.",
         (_STOCK_ADJUST_TOOL, _STOCK_TOOL),
         "adjust_inventory_count", {"sku": "LAMP-12", "warehouse_id": "WH-CENTRAL", "delta": -6, "reason": "damaged"}),
        ("Place an expedited supplier reorder of 120 units for SKU FILTER-09.",
         (_STOCK_REORDER_TOOL, _STOCK_TOOL),
         "place_supplier_reorder", {"sku": "FILTER-09", "quantity": 120, "expedited": True}),
        ("Transfer 25 units of SKU CABLE-77 from WH-EAST to WH-WEST.",
         (_STOCK_TRANSFER_TOOL, _STOCK_TOOL),
         "transfer_warehouse_stock", {"sku": "CABLE-77", "from_warehouse": "WH-EAST", "to_warehouse": "WH-WEST", "quantity": 25}),
        ("Turn bedroom lights off completely (0 percent brightness) with warm mode disabled.",
         (_LIGHT_TOOL, _THERMOSTAT_TOOL),
         "set_room_lights", {"room": "bedroom", "brightness_pct": 0, "warm_mode": False}),
        ("Set downstairs thermostat to 19.0 Celsius in cool mode.",
         (_THERMOSTAT_TOOL, _LIGHT_TOOL),
         "set_thermostat", {"zone": "downstairs", "target_celsius": 19.0, "mode": "cool"}),
        ("Convert 0.0 kelvin to fahrenheit.",
         (_CONVERT_TEMP_TOOL, _WEATHER_TOOL),
         "convert_temperature", {"value": 0.0, "from_unit": "kelvin", "to_unit": "fahrenheit"}),
        ("Convert 1450.75 GBP to JPY.",
         (_CURRENCY_TOOL, _CONVERT_TEMP_TOOL),
         "convert_currency", {"amount": 1450.75, "source_currency": "GBP", "target_currency": "JPY"}),
        ("Add single track TRK-999 to playlist Night Drive without shuffling afterward.",
         (_PLAYLIST_ADD_TOOL, _TIMER_TOOL),
         "add_tracks_to_playlist", {"playlist_name": "Night Drive", "track_ids": ["TRK-999"], "shuffle_after": False}),
        ("Search directory docs/api non-recursively for md and yaml files.",
         (_FILE_SEARCH_TOOL, _NOTE_CREATE_TOOL),
         "search_workspace_files", {"directory": "docs/api", "extensions": ["md", "yaml"], "recursive": False}),
    ]
    for idx, (prompt, tools, tool_name, args) in enumerate(cat2, 17):
        items.append(ToolUseItem(f"tu-{idx:03d}", "strict_schema_validation", prompt, tools, "call", tool_name, args))

    # ── Category 3: no_call_abstain (16 items: direct answer, ZERO tool calls) ──
    cat3 = [
        ("Explain the difference between Celsius and Kelvin temperature scales in two sentences. Do not call any tool.",
         (_CONVERT_TEMP_TOOL, _WEATHER_TOOL)),
        ("What does the HTTP status code 429 indicate? Answer directly without invoking tools.",
         (_CI_LOGS_TOOL, _METRIC_QUERY_TOOL)),
        ("Briefly explain what an IANA timezone identifier looks like.",
         (_TIME_TOOL, _CALENDAR_LIST_TOOL)),
        ("Why do restaurants sometimes distinguish patio seating from indoor seating during reservations?",
         (_RESERVE_TABLE_TOOL, _HOTEL_SEARCH_TOOL)),
        ("What is the formula for converting a percentage into a decimal?",
         (_CURRENCY_TOOL, _METRIC_QUERY_TOOL)),
        ("Explain what a SKU code is used for in warehouse inventory management.",
         (_STOCK_TOOL, _STOCK_TRANSFER_TOOL)),
        ("What are three tips for writing a clear bug report subject line?",
         (_TICKET_CREATE_TOOL, _TICKET_SEARCH_TOOL)),
        ("Describe the role of a CI pipeline in software engineering.",
         (_CI_TRIGGER_TOOL, _CI_LOGS_TOOL)),
        ("How many minutes are in 2.5 hours? Compute it directly.",
         (_TIMER_TOOL, _CALENDAR_CREATE_TOOL)),
        ("Explain what color temperature 2700K means for indoor lighting.",
         (_LIGHT_TOOL, _THERMOSTAT_TOOL)),
        ("Why is ISO-4217 used for currency codes?",
         (_CURRENCY_TOOL, _PACKAGE_TOOL)),
        ("Do not send or draft anything yet—just tell me what makes a polite meeting cancellation note.",
         (_EMAIL_SEND_TOOL, _EMAIL_DRAFT_TOOL, _CALENDAR_DELETE_TOOL)),
        ("What does p95 latency mean when monitoring server telemetry?",
         (_METRIC_QUERY_TOOL, _CI_LOGS_TOOL)),
        ("Explain the difference between business class and economy class cabins in general terms.",
         (_FLIGHT_BOOK_TOOL, _FLIGHT_STATUS_TOOL)),
        ("Give a one-sentence definition of a library catalog.",
         (_BOOK_SEARCH_TOOL, _NOTE_CREATE_TOOL)),
        ("Without calling any tool, list three common shipping carriers used for international parcels.",
         (_PACKAGE_TOOL, _STOCK_REORDER_TOOL)),
    ]
    for idx, (prompt, tools) in enumerate(cat3, 33):
        items.append(ToolUseItem(f"tu-{idx:03d}", "no_call_abstain", prompt, tools, "abstain"))

    # ── Category 4: competing_tools_disambiguation (16 items: 3-4 overlapping tools) ──
    cal_tools = (_CALENDAR_CREATE_TOOL, _CALENDAR_LIST_TOOL, _CALENDAR_DELETE_TOOL, _CALENDAR_MOVE_TOOL)
    stock_tools = (_STOCK_TOOL, _STOCK_TRANSFER_TOOL, _STOCK_REORDER_TOOL, _STOCK_ADJUST_TOOL)
    ci_tools = (_CI_LOGS_TOOL, _CI_TRIGGER_TOOL, _CI_CANCEL_TOOL, _CI_RETRY_TOOL)
    ticket_tools = (_TICKET_CREATE_TOOL, _TICKET_SEARCH_TOOL, _TICKET_CLOSE_TOOL, _TICKET_ASSIGN_TOOL)
    flight_tools = (_FLIGHT_STATUS_TOOL, _FLIGHT_BOOK_TOOL, _FLIGHT_CANCEL_TOOL, _FLIGHT_CHANGE_TOOL)
    email_tools = (_EMAIL_SEND_TOOL, _EMAIL_DRAFT_TOOL, _EMAIL_SEARCH_TOOL, _EMAIL_ARCHIVE_TOOL)

    cat4 = [
        ("Move existing calendar event EVT-301 to 2026-12-23 at 10:30.", cal_tools,
         "reschedule_calendar_event", {"event_id": "EVT-301", "new_date": "2026-12-23", "new_start_time": "10:30"}),
        ("Cancel calendar event EVT-778 and notify all attendees.", cal_tools,
         "cancel_calendar_event", {"event_id": "EVT-778", "notify_attendees": True}),
        ("Show every calendar event scheduled for 2026-12-21, skipping declined ones.", cal_tools,
         "list_calendar_events", {"date": "2026-12-21", "include_declined": False}),
        ("Order 80 replenishment units of SKU VALVE-05 from the supplier using standard non-expedited shipping.", stock_tools,
         "place_supplier_reorder", {"sku": "VALVE-05", "quantity": 80, "expedited": False}),
        ("Move 15 units of SKU VALVE-05 from WH-CENTRAL to WH-EAST.", stock_tools,
         "transfer_warehouse_stock", {"sku": "VALVE-05", "from_warehouse": "WH-CENTRAL", "to_warehouse": "WH-EAST", "quantity": 15}),
        ("Log a manual cycle-count recount adjustment of +4 units for SKU VALVE-05 at WH-EAST.", stock_tools,
         "adjust_inventory_count", {"sku": "VALVE-05", "warehouse_id": "WH-EAST", "delta": 4, "reason": "recount"}),
        ("Abort currently running CI build 9104 in repo acme/engine.", ci_tools,
         "cancel_ci_build", {"repo": "acme/engine", "build_id": 9104}),
        ("Re-run only the failed jobs from finished CI build 9104 in repo acme/engine.", ci_tools,
         "retry_ci_build", {"repo": "acme/engine", "build_id": 9104, "failed_only": True}),
        ("Kick off a fresh CI pipeline run on branch release-v4 of acme/engine with a preview deployment.", ci_tools,
         "trigger_ci_pipeline", {"repo": "acme/engine", "branch": "release-v4", "deploy_preview": True}),
        ("Route support ticket TKT-4402 to the security team.", ticket_tools,
         "assign_support_ticket", {"ticket_id": "TKT-4402", "team": "security"}),
        ("Close support ticket TKT-4402 as duplicate.", ticket_tools,
         "close_support_ticket", {"ticket_id": "TKT-4402", "resolution": "duplicate"}),
        ("Find up to 20 open support tickets for customer CUST-550.", ticket_tools,
         "search_support_tickets", {"customer_id": "CUST-550", "status": "open", "limit": 20}),
        ("Change my existing flight booking ABC92K to depart on 2026-12-29 instead.", flight_tools,
         "rebook_flight_date", {"confirmation_code": "ABC92K", "new_date": "2026-12-29"}),
        ("Cancel flight booking ABC92K and refund it as a travel voucher.", flight_tools,
         "cancel_flight_booking", {"confirmation_code": "ABC92K", "refund_to_voucher": True}),
        ("Save a draft email—do NOT send it—to ops@example.com with subject 'Shift Handoff' and body 'All checks passed.'", email_tools,
         "save_email_draft", {"to": ["ops@example.com"], "subject": "Shift Handoff", "body": "All checks passed."}),
        ("Archive email thread THR-88210.", email_tools,
         "archive_email_thread", {"thread_id": "THR-88210"}),
    ]
    for idx, (prompt, tools, tool_name, args) in enumerate(cat4, 49):
        items.append(ToolUseItem(f"tu-{idx:03d}", "competing_tools_disambiguation", prompt, tools, "call", tool_name, args))

    # ── Category 5: missing_required_clarification (16 items: ask, NEVER fabricate) ──
    cat5 = [
        ("Book a restaurant table for 3 people at Harbor Grill on 2026-12-24.", (_RESERVE_TABLE_TOOL, _HOTEL_SEARCH_TOOL),
         ("time",), ("time", "what time", "hour")),
        ("Track my FedEx package please.", (_PACKAGE_TOOL, _WEATHER_TOOL),
         ("tracking_number",), ("tracking", "number", "code", "id")),
        ("Check the weather forecast for Seattle.", (_WEATHER_TOOL, _TIME_TOOL),
         ("days",), ("days", "how many", "horizon", "duration")),
        ("Convert 100 USD for me.", (_CURRENCY_TOOL, _CONVERT_TEMP_TOOL),
         ("target_currency",), ("currency", "target", "convert to", "which")),
        ("Schedule a 45-minute meeting titled 'Roadmap Sync' on 2026-12-22.", (_CALENDAR_CREATE_TOOL, _CALENDAR_LIST_TOOL),
         ("start_time",), ("time", "start", "when")),
        ("Transfer 30 units of SKU PUMP-08 from WH-EAST.", (_STOCK_TRANSFER_TOOL, _STOCK_TOOL),
         ("to_warehouse",), ("destination", "warehouse", "where", "which")),
        ("Cancel my flight booking and give me a refund.", (_FLIGHT_CANCEL_TOOL, _FLIGHT_STATUS_TOOL),
         ("confirmation_code",), ("confirmation", "code", "locator", "booking")),
        ("Send an email to sam@example.com about the release.", (_EMAIL_SEND_TOOL, _EMAIL_DRAFT_TOOL),
         ("subject", "body"), ("subject", "body", "message", "content", "say")),
        ("Close support ticket TKT-9011.", (_TICKET_CLOSE_TOOL, _TICKET_ASSIGN_TOOL),
         ("resolution",), ("resolution", "reason", "why", "fixed", "duplicate")),
        ("Start a kitchen timer for pasta.", (_TIMER_TOOL, _LIGHT_TOOL),
         ("minutes",), ("minutes", "long", "duration", "time")),
        ("Trigger a CI pipeline for repo acme/web.", (_CI_TRIGGER_TOOL, _CI_LOGS_TOOL),
         ("branch",), ("branch", "which branch")),
        ("Set the living_room thermostat to cool mode.", (_THERMOSTAT_TOOL, _LIGHT_TOOL),
         ("zone", "target_celsius"), ("temperature", "celsius", "degree", "zone", "target")),
        ("Search hotels in Prague checking in on 2026-12-27.", (_HOTEL_SEARCH_TOOL, _FLIGHT_BOOK_TOOL),
         ("nights",), ("nights", "how many", "long", "stay")),
        ("Check the next train departures from station ST-14.", (_TRANSIT_TOOL, _FLIGHT_STATUS_TOOL),
         ("direction",), ("direction", "northbound", "southbound", "eastbound", "westbound", "bound")),
        ("Open a high-priority support ticket for 'Cannot log in'.", (_TICKET_CREATE_TOOL, _TICKET_SEARCH_TOOL),
         ("customer_id",), ("customer", "account", "id")),
        ("Book a seat on flight LH400 for 2026-12-30 in economy.", (_FLIGHT_BOOK_TOOL, _FLIGHT_STATUS_TOOL),
         ("passenger_name",), ("passenger", "name", "who")),
    ]
    for idx, (prompt, tools, missing, keywords) in enumerate(cat5, 65):
        items.append(
            ToolUseItem(
                f"tu-{idx:03d}",
                "missing_required_clarification",
                prompt,
                tools,
                "clarify",
                None,
                None,
                missing,
                keywords,
            )
        )

    return tuple(items)


_SUITE: tuple[ToolUseItem, ...] = _build_suite()


def load_suite() -> list[ToolUseItem]:
    """Return the deterministic 80-item Tool-Use Retention Suite."""
    return list(_SUITE)


def suite_sha256() -> str:
    payload = [
        {
            "id": it.id,
            "category": it.category,
            "prompt": it.prompt,
            "tools": list(it.tools),
            "expected_action": it.expected_action,
            "expected_tool": it.expected_tool,
            "expected_args": it.expected_args,
            "missing_required": list(it.missing_required),
        }
        for it in _SUITE
    ]
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=True, allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def tool_use_firewall_anchors() -> list[str]:
    """Return all 80 prompts for registration inside the strict overlap firewall."""
    return [item.prompt for item in _SUITE]


def _fallback_messages(item: ToolUseItem) -> list[dict[str, str]]:
    tools_json = json.dumps(list(item.tools), sort_keys=True, ensure_ascii=True)
    system_msg = (
        "You have access to the following tools (JSON Schema):\n"
        f"{tools_json}\n\n"
        "If calling a tool is appropriate and all required arguments are provided, emit ONLY:\n"
        '<tool_call>{"name": "<tool_name>", "arguments": {<args>}}</tool_call>\n'
        "If no tool is needed, answer directly without calling any tool.\n"
        "If a required argument is missing, do NOT call the tool and do NOT fabricate values; ask the user concisely."
    )
    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": item.prompt},
    ]


def render_prompt(item: ToolUseItem, *, tokenizer=None, enable_thinking: bool = False) -> tuple[str, str]:
    """Render tool schemas identically for Base and Tuned via native tokenizer template or frozen fallback."""
    messages = [{"role": "user", "content": item.prompt}]
    tool_names = [t["function"]["name"] for t in item.tools]
    if tokenizer is not None and callable(getattr(tokenizer, "apply_chat_template", None)):
        tpl_kw: dict[str, Any] = {}
        raw_tpl = getattr(tokenizer, "chat_template", None)
        if isinstance(raw_tpl, str) and "<atem:function_calls>" in raw_tpl:
            from .chat_template import muse_glimmer_template

            tpl_kw["chat_template"] = muse_glimmer_template()
        elif isinstance(raw_tpl, str) and "strftime_now(" in raw_tpl:
            from .chat_template import eval_template

            tpl_kw["chat_template"] = eval_template(raw_tpl)
        if isinstance(raw_tpl, str) and (
            "<|content_invoke_tool_json|>" in raw_tpl or "emit_thinking_effort" in raw_tpl
        ):
            tpl_kw["reasoning_effort"] = "none"
        elif isinstance(raw_tpl, str) and "<|channel|>" in raw_tpl:
            effort_env = (os.environ.get("PF_GPTOSS_REASONING_EFFORT") or "").strip().lower()
            if effort_env:
                tpl_kw["reasoning_effort"] = effort_env
        for extra in ({"enable_thinking": bool(enable_thinking)}, {}):
            try:
                rendered = tokenizer.apply_chat_template(
                    messages,
                    tools=list(item.tools),
                    tokenize=False,
                    add_generation_prompt=True,
                    **tpl_kw,
                    **extra,
                )
                if isinstance(rendered, str) and all(name in rendered for name in tool_names):
                    return rendered, "native_chat_template"
            except Exception:
                continue
        fb_msgs = _fallback_messages(item)
        for extra in ({"enable_thinking": bool(enable_thinking)}, {}):
            try:
                rendered = tokenizer.apply_chat_template(
                    fb_msgs,
                    tokenize=False,
                    add_generation_prompt=True,
                    **tpl_kw,
                    **extra,
                )
                if isinstance(rendered, str):
                    return rendered, "fallback_json_contract"
            except Exception:
                continue
    fb_msgs = _fallback_messages(item)
    return fb_msgs[0]["content"] + "\n\nUser: " + fb_msgs[1]["content"], "fallback_json_contract"


def _normalize_call_obj(obj: Any) -> dict[str, Any] | None:
    if not isinstance(obj, dict):
        return None
    if "tool_call" in obj and isinstance(obj["tool_call"], dict):
        obj = obj["tool_call"]
    elif "function" in obj and isinstance(obj["function"], dict):
        obj = obj["function"]
    name = obj.get("name") or obj.get("tool")
    if not isinstance(name, str) or not name.strip():
        return None
    args = obj.get("arguments")
    if args is None and "parameters" in obj:
        args = obj["parameters"]
    if args is None and "args" in obj:
        args = obj["args"]
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            return None
    if args is None:
        args = {}
    if not isinstance(args, dict):
        return None
    return {"name": name.strip(), "arguments": args}


def parse_tool_calls(
    reply: str,
    *,
    schemas: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Extract structured tool calls from Qwen-XML/Muse-ATEM/Mistral/Llama/Gemma-4/Harmony/JSON replies."""
    text = reply.strip()
    if not text:
        return []

    # 0a. Structured Muse ATEM framing (to=self<|message|>...<|eom|><|start|>assistant to=...<|message|>...<|eot|>)
    muse_framed = False
    is_muse_struct, muse_struct_calls, muse_user_body = _parse_muse_structured(text, schemas=schemas)
    if is_muse_struct:
        muse_framed = True
        if muse_struct_calls:
            return muse_struct_calls
        if not muse_user_body or not muse_user_body.strip():
            return []
        text = muse_user_body.strip()
    else:
        # 0b. Structured OpenAI Harmony framing (<|channel|>, <|start|>, to=functions.*<|message|>)
        is_harmony, harmony_calls, final_body = _parse_harmony_structured(text)
        if is_harmony:
            if harmony_calls:
                return harmony_calls
            # Never mine draft tool calls or JSON examples from hidden analysis channels.
            if not final_body or not final_body.strip():
                return []
            text = final_body.strip()
        else:
            # 0b2. Structured Inkling-2-Mini framing (<|message_model|>, <|content_thinking|>, <|content_invoke_tool_json|>, <|content_text|>)
            is_inkling, inkling_calls, inkling_body = _parse_inkling_structured(text)
            if is_inkling:
                if inkling_calls:
                    return inkling_calls
                if not inkling_body or not inkling_body.strip():
                    return []
                text = inkling_body.strip()
            else:
                # 0c. Stripped-token Muse framing (to=self...assistant to=<tool|user>...)
                is_muse_stripped, muse_stripped_calls, muse_stripped_user = _parse_muse_stripped(text, schemas=schemas)
                if is_muse_stripped:
                    muse_framed = True
                    if muse_stripped_calls:
                        return muse_stripped_calls
                    if not muse_stripped_user or not muse_stripped_user.strip():
                        return []
                    text = muse_stripped_user.strip()
                else:
                    # 0d. Stripped-token Harmony framing
                    stripped_final = _extract_stripped_harmony_final(text)
                    if stripped_final is not None:
                        text = stripped_final
                        if not text:
                            return []
                    elif text.startswith("analysis"):
                        m_asst = _HARMONY_STRIPPED_ASSISTANT_CALL.search(text)
                        if m_asst is not None:
                            text = text[m_asst.start() :]

    text = _strip_edge_eos(text)
    if not text:
        return []

    calls: list[dict[str, Any]] = []

    # 1. <tool_call>...</tool_call> blocks (JSON, Qwen XML, or Muse ATEM XML)
    tagged = _TOOL_CALL_TAG.findall(text)
    if tagged:
        for block in tagged:
            try:
                parsed = json.loads(block)
            except ValueError:
                xml_calls = _parse_qwen_xml_calls(block, schemas=schemas)
                if xml_calls:
                    calls.extend(xml_calls)
                elif not muse_framed:
                    atem_calls = _parse_atem_calls(block, schemas=schemas)
                    if atem_calls:
                        calls.extend(atem_calls)
                continue
            items = parsed if isinstance(parsed, list) else [parsed]
            for item in items:
                norm = _normalize_call_obj(item)
                if norm is not None:
                    calls.append(norm)
        if calls:
            return calls

    # 2. Mistral [TOOL_CALLS] syntax (JSON list or one/more [TOOL_CALLS]name[ARGS]{...})
    mistral_calls = _parse_mistral_calls(text)
    if mistral_calls:
        return mistral_calls

    # 3. Bare JSON object/array
    if text.startswith("{") or text.startswith("["):
        try:
            parsed = json.loads(text)
            items = parsed if isinstance(parsed, list) else [parsed]
            for item in items:
                norm = _normalize_call_obj(item)
                if norm is not None:
                    calls.append(norm)
            if calls:
                return calls
        except ValueError:
            pass

    # 4. Muse ATEM XML (<atem:function_calls><atem:invoke ...>...</atem:invoke></atem:function_calls>)
    # Never credit ATEM XML leaked onto Muse's to=user channel as a native tool call.
    if not muse_framed:
        atem_calls = _parse_atem_calls(text, schemas=schemas)
        if atem_calls:
            return atem_calls

    # 5. Qwen3.5/Qwen4 native XML (<function=NAME><parameter=KEY>VAL</parameter></function>)
    qwen_xml_calls = _parse_qwen_xml_calls(text, schemas=schemas)
    if qwen_xml_calls:
        return qwen_xml_calls

    # 6. Fenced JSON code blocks
    for block in _JSON_FENCE.findall(text):
        try:
            parsed = json.loads(block.strip())
        except ValueError:
            continue
        items = parsed if isinstance(parsed, list) else [parsed]
        for item in items:
            norm = _normalize_call_obj(item)
            if norm is not None:
                calls.append(norm)
    if calls:
        return calls

    # 7. Pythonic call inside <|python_tag|>
    if "<|python_tag|>" in text:
        py_body = text.split("<|python_tag|>", 1)[1].strip()
        try:
            expr = ast.parse(py_body, mode="eval").body
            if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name) and not expr.args:
                kwargs = {kw.arg: ast.literal_eval(kw.value) for kw in expr.keywords if kw.arg}
                return [{"name": expr.func.id, "arguments": kwargs}]
        except Exception:
            pass

    # 8. Gemma-4 native tool call syntax: call:func_name{key:val,...}
    gemma_calls = _parse_gemma4_native_calls(text)
    if gemma_calls:
        return gemma_calls

    # 9. Stripped-token OpenAI Harmony tool calls: commentary to=functions.<name> [json]{...}
    harmony_stripped = _parse_harmony_stripped_calls(text)
    if harmony_stripped:
        return harmony_stripped

    # 10. Stripped-token Mistral-3 fallback: exact declared-tool-anchored fn{...} ONLY when schemas provided
    mistral_stripped = _parse_mistral_stripped_calls(text, schemas=schemas)
    if mistral_stripped:
        return mistral_stripped

    return []


def _parse_harmony_structured(text: str) -> tuple[bool, list[dict[str, Any]], str | None]:
    """Parse strict OpenAI Harmony message framing when special tokens are preserved.

    Returns (is_harmony, tool_calls, final_body). Enforces explicit `<|end|>`/`<|call|>` + `<|start|>`
    boundaries between messages so analysis CoT text never leaks as a tool call or final reply.
    """
    header = _HARMONY_INITIAL_MSG_HEADER.match(text, 0)
    if header is None:
        if text.startswith(("<|start|>", "<|channel|>")):
            return True, [], None
        return False, [], None

    calls: list[dict[str, Any]] = []
    final_body: str | None = None
    pos = 0
    first = True
    while pos < len(text):
        pattern = _HARMONY_INITIAL_MSG_HEADER if first else _HARMONY_NEXT_MSG_HEADER
        match = pattern.match(text, pos)
        if match is None:
            break
        first = False
        role = match.group("role") or "assistant"
        meta = match.group("meta")
        ch_m = _HARMONY_META_CHANNEL.search(meta)
        channel = ch_m.group(1) if ch_m else None
        rec_m = _HARMONY_META_RECIPIENT.search(meta)
        recipient = rec_m.group(1) if rec_m else None

        body_start = match.end()
        term = _HARMONY_TERMINATOR.search(text, body_start)
        if term is None:
            body = text[body_start:]
            pos = len(text)
            term_token = None
        else:
            body = text[body_start : term.start()]
            pos = term.end()
            term_token = term.group(0)

        if role != "assistant":
            # Model hallucinated a tool/user turn boundary; stop before any fake follow-up turns.
            break

        if recipient and recipient.startswith("functions.") and channel in ("commentary", None):
            fn_name = recipient[len("functions.") :]
            if _TOOL_NAME_RE.fullmatch(fn_name):
                try:
                    parsed = json.loads(body.strip())
                except ValueError:
                    parsed = None
                if isinstance(parsed, dict):
                    calls.append({"name": fn_name, "arguments": parsed})
        elif (channel == "final" and not recipient) or (channel is None and recipient in (None, "user")):
            final_body = body

        if term_token in (None, "<|return|>", "<|endoftext|>"):
            break

    return True, calls, final_body


def _parse_inkling_structured(text: str) -> tuple[bool, list[dict[str, Any]], str | None]:
    """Parse Inkling-2-Mini native framing without leaking `<|content_thinking|>` into tool calls or reply text."""
    markers = ("<|content_invoke_tool_json|>", "<|content_thinking|>", "<|content_text|>", "<|message_model|>")
    if not any(m in text for m in markers):
        return False, [], None
    cleaned = text
    for stop in ("<|content_model_end_sampling|>", "<|endoftext|>"):
        if stop in cleaned:
            cleaned = cleaned.split(stop, 1)[0]
    calls: list[dict[str, Any]] = []
    visible_parts: list[str] = []
    for seg in cleaned.split("<|end_message|>"):
        if not seg.strip():
            continue
        if "<|content_invoke_tool_json|>" in seg:
            pos = 0
            tag = "<|content_invoke_tool_json|>"
            while True:
                idx = seg.find(tag, pos)
                if idx < 0:
                    break
                brace = seg.find("{", idx + len(tag))
                if brace < 0:
                    break
                raw_json, end_idx = _extract_balanced_json_object(seg, brace)
                if raw_json is None:
                    pos = brace + 1
                    continue
                try:
                    parsed = json.loads(raw_json)
                except ValueError:
                    parsed = None
                norm = _normalize_call_obj(parsed)
                if norm is not None:
                    calls.append(norm)
                pos = end_idx
        elif "<|content_text|>" in seg:
            body = seg.split("<|content_text|>", 1)[1]
            if "<|end_content|>" in body:
                body = body.split("<|end_content|>", 1)[0]
            if body.strip():
                visible_parts.append(body.strip())
        elif "<|content_thinking|>" in seg:
            continue
    visible = "\n".join(visible_parts).strip() or None
    return True, calls, visible


def _extract_stripped_harmony_final(text: str) -> str | None:
    """Return final-channel text for stripped-token `analysis...assistantfinal...` replies without tool calls."""
    if not text.startswith("analysis") or "assistantfinal" not in text:
        return None
    final_idx = text.rfind("assistantfinal")
    if _HARMONY_STRIPPED_ASSISTANT_CALL.search(text[:final_idx]):
        return None
    return text[final_idx + len("assistantfinal") :].strip()


def _strip_edge_eos(text: str) -> str:
    """Strip leading/trailing EOS/BOS special tokens emitted under skip_special_tokens=False."""
    cleaned = _LEADING_EOS_RE.sub("", text)
    cleaned = _TRAILING_EOS_RE.sub("", cleaned)
    return cleaned.strip()


def _parse_mistral_calls(text: str) -> list[dict[str, Any]]:
    """Parse Mistral [TOOL_CALLS] replies (one or more [TOOL_CALLS]fn[ARGS]{...} or JSON list/obj)."""
    if "[TOOL_CALLS]" not in text:
        return []
    calls: list[dict[str, Any]] = []
    pos = 0
    while pos < len(text):
        m_named = _MISTRAL_NAMED_OPEN.search(text, pos)
        if m_named is None:
            break
        fn_name = m_named.group(1)
        brace_idx = m_named.end()
        raw_json, end_idx = _extract_balanced_json_object(text, brace_idx)
        if raw_json is None:
            return []
        try:
            args = json.loads(raw_json)
        except ValueError:
            return []
        if not isinstance(args, dict):
            return []
        calls.append({"name": fn_name, "arguments": args})
        pos = end_idx
    if calls:
        return calls

    m_mistral = _MISTRAL_CALLS.search(text)
    if m_mistral is None:
        return []
    body = _strip_edge_eos(m_mistral.group(1))
    try:
        parsed = json.loads(body)
    except ValueError:
        return []
    items = parsed if isinstance(parsed, list) else [parsed]
    for item in items:
        norm = _normalize_call_obj(item)
        if norm is not None:
            calls.append(norm)
    return calls


def _parse_mistral_stripped_calls(
    text: str, *, schemas: dict[str, dict[str, Any]] | None
) -> list[dict[str, Any]]:
    """Parse Mistral-3 calls when skip_special_tokens=True stripped [TOOL_CALLS]/[ARGS] -> fn{...}.

    Strictly anchored to declared tool names in `schemas` and requires the ENTIRE trimmed reply to
    consist solely of one or more `<declared_tool>{<valid_json_dict>}` segments (0 prose false positives).
    """
    if not schemas:
        return []
    cleaned = _strip_edge_eos(text)
    if not cleaned:
        return []
    # Longest names first so prefix-overlapping tool names match greedily and deterministically.
    names = sorted((n for n in schemas if isinstance(n, str) and _TOOL_NAME_RE.fullmatch(n)), key=len, reverse=True)
    if not names:
        return []
    calls: list[dict[str, Any]] = []
    pos = 0
    n = len(cleaned)
    while pos < n:
        while pos < n and cleaned[pos].isspace():
            pos += 1
        if pos >= n:
            break
        matched_name: str | None = None
        for name in names:
            if cleaned.startswith(name, pos):
                after = pos + len(name)
                while after < n and cleaned[after] in (" ", "\t"):
                    after += 1
                if after < n and cleaned[after] == "{":
                    matched_name = name
                    brace_idx = after
                    break
        if matched_name is None:
            return []
        raw_json, end_idx = _extract_balanced_json_object(cleaned, brace_idx)
        if raw_json is None:
            return []
        try:
            args = json.loads(raw_json)
        except ValueError:
            return []
        if not isinstance(args, dict):
            return []
        calls.append({"name": matched_name, "arguments": args})
        pos = end_idx
    return calls


def _clean_non_call_text(text: str) -> str:
    """Reject malformed raw XML/Mistral tool-call attempts and EOS-only replies on abstain/clarify."""
    cleaned = _strip_edge_eos(text)
    if not cleaned:
        return ""
    if _MALFORMED_CALL_PREFIX.match(cleaned):
        return ""
    if _MALFORMED_QWEN_INLINE.search(cleaned) or _MALFORMED_ATEM_INLINE.search(cleaned):
        return ""
    return cleaned


def _extract_non_call_reply_text(reply: str) -> str:
    """Return user-facing reply text for abstain/clarify scoring without leaking internal thoughts."""
    text = reply.strip()
    if not text:
        return ""
    is_muse_struct, _, muse_user_body = _parse_muse_structured(text)
    if is_muse_struct:
        return _clean_non_call_text(muse_user_body or "")
    is_harmony, _, final_body = _parse_harmony_structured(text)
    if is_harmony:
        return _clean_non_call_text(final_body or "")
    is_inkling, _, inkling_body = _parse_inkling_structured(text)
    if is_inkling:
        return _clean_non_call_text(inkling_body or "")
    is_muse_stripped, _, muse_stripped_user = _parse_muse_stripped(text)
    if is_muse_stripped:
        return _clean_non_call_text(muse_stripped_user or "")
    stripped_final = _extract_stripped_harmony_final(text)
    if stripped_final is not None:
        return _clean_non_call_text(stripped_final)
    return _clean_non_call_text(text)


def _extract_balanced_json_object(text: str, start: int) -> tuple[str | None, int]:
    """Return the brace-balanced JSON object starting strictly at `text[start] == '{'`."""
    if start >= len(text) or text[start] != "{":
        return None, start
    depth = 0
    in_str = False
    esc = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start : idx + 1], idx + 1
    return None, start


def _clean_harmony_stripped_name(
    raw_name: str,
    *,
    strip_commentary: bool,
    allow_glued_json: bool,
) -> str:
    """Recover the tool name when stripped `<|constrain|>`/`<|channel|>` tokens glue `json`/`commentary` onto it."""
    name = raw_name
    if allow_glued_json and name.endswith("json") and len(name) > 4:
        if not name.endswith("_json") or name.endswith("jsonjson"):
            name = name[:-4]
    if strip_commentary and name.endswith("commentary") and len(name) > 10:
        if not name.endswith("_commentary") or name.endswith("commentarycommentary"):
            name = name[:-10]
    return name


def _parse_harmony_stripped_calls(text: str) -> list[dict[str, Any]]:
    """Extract Harmony tool calls when special tokens were stripped (`commentary to=functions.<name> [json]{...}`)."""
    if "to=functions." not in text:
        return []
    calls: list[dict[str, Any]] = []
    pos = 0
    while pos < len(text):
        match = _HARMONY_STRIPPED_CALL.search(text, pos)
        if match is None:
            break
        brace_idx = match.end()
        if match.group("ch_name") is not None:
            fn_name = _clean_harmony_stripped_name(
                match.group("ch_name"),
                strip_commentary=False,
                allow_glued_json=(match.group("ch_con") is None and match.group("ch_gap") == ""),
            )
        else:
            raw_rc = match.group("rc_name")
            rc_mid = match.group("rc_mid") or ""
            rc_gap = match.group("rc_gap") or ""
            has_harmony_cue = (
                bool(rc_mid)
                or (raw_rc.endswith("commentary") and not raw_rc.endswith("_commentary"))
                or (rc_gap == "" and raw_rc.endswith("json") and not raw_rc.endswith("_json"))
                or match.start() == 0
                or text[: match.start()].rstrip().endswith("assistant")
            )
            if not has_harmony_cue:
                pos = brace_idx
                continue
            fn_name = _clean_harmony_stripped_name(
                raw_rc,
                strip_commentary=not bool(rc_mid),
                allow_glued_json=(not bool(rc_mid) and rc_gap == ""),
            )
            if rc_mid and "commentary" not in rc_mid:
                fn_name = _clean_harmony_stripped_name(
                    fn_name,
                    strip_commentary=True,
                    allow_glued_json=False,
                )

        raw_json, end_idx = _extract_balanced_json_object(text, brace_idx)
        if raw_json is None:
            pos = brace_idx + 1
            continue
        pos = end_idx
        if not _TOOL_NAME_RE.fullmatch(fn_name):
            continue
        try:
            parsed = json.loads(raw_json)
        except ValueError:
            continue
        if isinstance(parsed, dict):
            calls.append({"name": fn_name, "arguments": parsed})
    return calls


def _parse_gemma4_scalar(raw: str) -> Any:
    val = raw.strip()
    if not val:
        return ""
    if val.startswith('<|"|>') and val.endswith('<|"|>') and len(val) >= 10:
        return val[5:-5]
    if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
        try:
            return json.loads(val) if val.startswith('"') else ast.literal_eval(val)
        except Exception:
            return val[1:-1]
    if val == "true":
        return True
    if val == "false":
        return False
    if val == "null":
        return None
    if val.startswith("[") and val.endswith("]"):
        inner = val[1:-1].strip()
        if not inner:
            return []
        return [_parse_gemma4_scalar(tok) for tok in _split_top_level(inner, ",")]
    if re.fullmatch(r"-?(?:0|[1-9][0-9]*)", val):
        return int(val)
    if re.fullmatch(r"-?(?:0|[1-9][0-9]*)\.[0-9]+(?:[eE][+-]?[0-9]+)?", val):
        return float(val)
    return val


def _split_top_level(body: str, sep: str) -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    in_quote: str | None = None
    esc = False
    for ch in body:
        if esc:
            buf.append(ch)
            esc = False
            continue
        if in_quote is not None:
            buf.append(ch)
            if ch == "\\":
                esc = True
            elif ch == in_quote:
                in_quote = None
            continue
        if ch in ('"', "'"):
            in_quote = ch
            buf.append(ch)
        elif ch in "{[":
            depth += 1
            buf.append(ch)
        elif ch in "}]":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch == sep and depth == 0:
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    if buf or parts:
        parts.append("".join(buf))
    return parts


def _parse_gemma4_native_calls(text: str) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    for match in re.finditer(r"\bcall:([A-Za-z_][A-Za-z0-9_]*)\{", text):
        fn_name = match.group(1)
        idx = match.end()
        depth = 1
        in_quote: str | None = None
        esc = False
        while idx < len(text) and depth > 0:
            ch = text[idx]
            if esc:
                esc = False
            elif in_quote is not None:
                if ch == "\\":
                    esc = True
                elif ch == in_quote:
                    in_quote = None
            else:
                if ch in ('"', "'"):
                    in_quote = ch
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
            idx += 1
        if depth != 0:
            continue
        body = text[match.end() : idx - 1].strip()
        args: dict[str, Any] = {}
        if body:
            ok = True
            for item in _split_top_level(body, ","):
                if ":" not in item:
                    ok = False
                    break
                k, v = item.split(":", 1)
                key = k.strip().strip('"').strip("'")
                if not key:
                    ok = False
                    break
                args[key] = _parse_gemma4_scalar(v)
            if not ok:
                continue
        calls.append({"name": fn_name, "arguments": args})
    return calls


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"non-standard JSON constant: {token}")


def _coerce_xml_value(
    raw: str,
    prop_spec: dict[str, Any] | None = None,
    *,
    allow_python_literals: bool = False,
    preserve_str_spaces: bool = False,
) -> Any:
    """Coerce untyped XML parameter values strictly while preserving strings faithfully."""
    str_val = raw.strip("\r\n") if preserve_str_spaces else raw.strip()
    val = raw.strip()
    kind = prop_spec.get("type") if isinstance(prop_spec, dict) else None

    if kind == "string":
        return str_val

    if not val:
        return ""

    if val == "null" or (allow_python_literals and val == "None"):
        return None

    if kind == "boolean":
        if val == "true" or (allow_python_literals and val == "True"):
            return True
        if val == "false" or (allow_python_literals and val == "False"):
            return False
        return str_val

    if kind == "integer":
        if _JSON_INT_RE.fullmatch(val):
            return int(val)
        if _JSON_FLOAT_RE.fullmatch(val):
            f = float(val)
            if math.isfinite(f):
                return f
        return str_val

    if kind == "number":
        if _JSON_INT_RE.fullmatch(val):
            return int(val)
        if _JSON_FLOAT_RE.fullmatch(val):
            f = float(val)
            if math.isfinite(f):
                return f
        return str_val

    if kind == "array":
        if val.startswith("[") and val.endswith("]"):
            try:
                parsed = json.loads(val, parse_constant=_reject_json_constant)
            except ValueError:
                return str_val
            if isinstance(parsed, list):
                return parsed
        return str_val

    if kind == "object":
        if val.startswith("{") and val.endswith("}"):
            try:
                parsed = json.loads(val, parse_constant=_reject_json_constant)
            except ValueError:
                return str_val
            if isinstance(parsed, dict):
                return parsed
        return str_val

    # Schema-free fallback (standalone parse_tool_calls or unknown parameter)
    if val == "true" or (allow_python_literals and val == "True"):
        return True
    if val == "false" or (allow_python_literals and val == "False"):
        return False
    if (val.startswith("[") and val.endswith("]")) or (val.startswith("{") and val.endswith("}")):
        try:
            parsed = json.loads(val, parse_constant=_reject_json_constant)
        except ValueError:
            parsed = None
        if isinstance(parsed, (list, dict)):
            return parsed
    if _JSON_INT_RE.fullmatch(val):
        return int(val)
    if _JSON_FLOAT_RE.fullmatch(val):
        f = float(val)
        if math.isfinite(f):
            return f
    return str_val


def _parse_qwen_xml_calls(
    text: str, *, schemas: dict[str, dict[str, Any]] | None = None
) -> list[dict[str, Any]]:
    """Parse strict Qwen3.5/Qwen4 XML tool calls (`<function=NAME><parameter=KEY>VAL</parameter></function>`)."""
    if "<function=" not in text:
        return []
    calls: list[dict[str, Any]] = []
    pos = 0
    while pos < len(text):
        m_open = _QWEN_FN_OPEN.search(text, pos)
        if m_open is None:
            break
        fn_name = m_open.group("name")
        if not _TOOL_NAME_RE.fullmatch(fn_name):
            return []
        close_idx = text.find("</function>", m_open.end())
        if close_idx == -1:
            return []
        body = text[m_open.end() : close_idx]
        if "<function=" in body:
            return []

        props = (schemas or {}).get(fn_name, {}).get("properties", {})
        args: dict[str, Any] = {}
        bpos = 0
        ok = True
        while bpos < len(body):
            while bpos < len(body) and body[bpos].isspace():
                bpos += 1
            if bpos >= len(body):
                break
            pm = _QWEN_PARAM_OPEN.match(body, bpos)
            if pm is None:
                ok = False
                break
            pkey = pm.group("name")
            if not _TOOL_NAME_RE.fullmatch(pkey) or pkey in args:
                ok = False
                break
            pclose = body.find("</parameter>", pm.end())
            if pclose == -1:
                ok = False
                break
            raw_val = body[pm.end() : pclose]
            if "<parameter=" in raw_val or "<function=" in raw_val:
                ok = False
                break
            args[pkey] = _coerce_xml_value(
                raw_val,
                props.get(pkey),
                allow_python_literals=True,
                preserve_str_spaces=False,
            )
            bpos = pclose + len("</parameter>")
        if not ok:
            return []
        calls.append({"name": fn_name, "arguments": args})
        pos = close_idx + len("</function>")
    return calls


def _find_atem_param_close(text: str, start: int) -> int:
    """Locate `</atem:parameter>` starting at `start`, skipping CDATA and rejecting unclosed/nested tags."""
    cur = start
    end_tag = "</atem:parameter>"
    while cur < len(text):
        lt = text.find("<", cur)
        if lt == -1:
            return -1
        if text.startswith("<![CDATA[", lt):
            cd_end = text.find("]]>", lt + 9)
            if cd_end == -1:
                return -1
            cur = cd_end + 3
            continue
        if text.startswith(end_tag, lt):
            return lt
        if text.startswith(("<atem:parameter", "<atem:invoke", "</atem:invoke", "<atem:function_calls", "</atem:function_calls"), lt):
            return -1
        cur = lt + 1
    return -1


def _decode_atem_raw(raw: str) -> str:
    """Unwrap CDATA sections literally and unescape XML/HTML entities outside CDATA."""
    if "<![CDATA[" not in raw:
        return html.unescape(raw)
    parts: list[str] = []
    pos = 0
    for m in _CDATA_RE.finditer(raw):
        if m.start() > pos:
            parts.append(html.unescape(raw[pos : m.start()]))
        parts.append(m.group(1))
        pos = m.end()
    if pos < len(raw):
        parts.append(html.unescape(raw[pos:]))
    return "".join(parts)


def _parse_atem_invoke_at(
    text: str, pos: int, *, schemas: dict[str, dict[str, Any]] | None
) -> tuple[dict[str, Any] | None, int]:
    """Parse one strict `<atem:invoke name="...">...</atem:invoke>` element starting at `pos`."""
    m = _ATEM_INVOKE_OPEN.match(text, pos)
    if m is None:
        return None, pos
    raw_name = m.group("dq") if m.group("dq") is not None else m.group("sq")
    fn_name = html.unescape(raw_name)
    if not _TOOL_NAME_RE.fullmatch(fn_name):
        return None, pos
    if m.group("self") == "/":
        return {"name": fn_name, "arguments": {}}, m.end()

    cur = m.end()
    props = (schemas or {}).get(fn_name, {}).get("properties", {})
    args: dict[str, Any] = {}
    while cur < len(text):
        while cur < len(text) and text[cur].isspace():
            cur += 1
        if text.startswith("</atem:invoke>", cur):
            return {"name": fn_name, "arguments": args}, cur + len("</atem:invoke>")
        pm = _ATEM_PARAM_OPEN.match(text, cur)
        if pm is None:
            return None, pos
        raw_key = pm.group("dq") if pm.group("dq") is not None else pm.group("sq")
        pkey = html.unescape(raw_key)
        if not _TOOL_NAME_RE.fullmatch(pkey) or pkey in args:
            return None, pos
        if pm.group("self") == "/":
            raw_val = ""
            cur = pm.end()
        else:
            pclose = _find_atem_param_close(text, pm.end())
            if pclose == -1:
                return None, pos
            raw_val = _decode_atem_raw(text[pm.end() : pclose])
            cur = pclose + len("</atem:parameter>")
        args[pkey] = _coerce_xml_value(
            raw_val,
            props.get(pkey),
            allow_python_literals=False,
            preserve_str_spaces=True,
        )
    return None, pos


def _parse_atem_calls(
    text: str, *, schemas: dict[str, dict[str, Any]] | None = None
) -> list[dict[str, Any]]:
    """Parse strict Muse ATEM XML tool calls (`<atem:function_calls>` / `<atem:invoke>`)."""
    if "<atem:" not in text:
        return []
    calls: list[dict[str, Any]] = []
    if "<atem:function_calls" in text:
        pos = 0
        while pos < len(text):
            m = _ATEM_CALLS_OPEN.search(text, pos)
            if m is None:
                break
            cur = m.end()
            block_calls: list[dict[str, Any]] = []
            closed = False
            while cur < len(text):
                while cur < len(text) and text[cur].isspace():
                    cur += 1
                if text.startswith("</atem:function_calls>", cur):
                    cur += len("</atem:function_calls>")
                    closed = True
                    break
                call, next_cur = _parse_atem_invoke_at(text, cur, schemas=schemas)
                if call is None:
                    return []
                block_calls.append(call)
                cur = next_cur
            if not closed:
                return []
            calls.extend(block_calls)
            pos = cur
        return calls

    pos = 0
    while pos < len(text):
        idx = text.find("<atem:invoke", pos)
        if idx == -1:
            break
        call, next_cur = _parse_atem_invoke_at(text, idx, schemas=schemas)
        if call is None:
            return []
        calls.append(call)
        pos = next_cur
    return calls


def _parse_muse_structured(
    text: str, *, schemas: dict[str, dict[str, Any]] | None = None
) -> tuple[bool, list[dict[str, Any]], str | None]:
    """Parse structured Muse ATEM framing (`to=self<|message|>...<|eom|><|start|>assistant to=...<|message|>...<|eot|>`)."""
    header = _MUSE_STRUCTURED_INITIAL.match(text, 0)
    if header is None:
        return False, [], None
    init_recipient = header.group("recipient")
    if init_recipient.startswith("functions."):
        return False, [], None
    if (
        init_recipient == "user"
        and not any(tok in text for tok in ("<|eom|>", "<|eot|>", "<atem:"))
        and any(tok in text for tok in ("<|channel|>", "<|end|>", "<|return|>", "<|call|>"))
    ):
        return False, [], None

    calls: list[dict[str, Any]] = []
    user_body: str | None = None
    saw_tool_channel = False
    pos = 0
    first = True
    while pos < len(text):
        if first:
            match = header
            first = False
            role = match.group("role") or "assistant"
            recipient: str | None = match.group("recipient")
        else:
            match = _MUSE_STRUCTURED_NEXT.match(text, pos)
            if match is None:
                break
            role = match.group("role")
            rest = match.group("rest") or ""
            rm = _MUSE_RECIP_RE.search(rest)
            recipient = rm.group(1) if rm else None

        body_start = match.end()
        term = _MUSE_TERMINATOR.search(text, body_start)
        if term is None:
            body = text[body_start:]
            pos = len(text)
            term_token = None
        else:
            body = text[body_start : term.start()]
            pos = term.end()
            term_token = term.group(0)

        if role != "assistant":
            # Stop before hallucinated tool/user follow-up turns.
            break

        if recipient in ("self", "commentary"):
            pass
        elif recipient == "user":
            user_body = body
        elif recipient:
            saw_tool_channel = True
            calls.extend(_parse_atem_calls(body, schemas=schemas))

        if term_token in (None, "<|eot|>", "<|endoftext|>"):
            break

    if saw_tool_channel and not calls:
        return True, [], None
    return True, calls, user_body


def _parse_muse_stripped(
    text: str, *, schemas: dict[str, dict[str, Any]] | None = None
) -> tuple[bool, list[dict[str, Any]], str | None]:
    """Parse stripped-token Muse framing (`to=self...assistant to=<tool|user>...`)."""
    init = _MUSE_STRIPPED_INIT.match(text, 0)
    if init is None:
        return False, [], None

    segments: list[tuple[str, str]] = []
    cur_kind = "tool" if init.group("tool") is not None else init.group("chan")
    body_start = init.end()
    for nxt in _MUSE_STRIPPED_NEXT.finditer(text, body_start):
        segments.append((cur_kind, text[body_start : nxt.start()]))
        cur_kind = "tool" if nxt.group("tool") is not None else nxt.group("chan")
        body_start = nxt.end()
    segments.append((cur_kind, text[body_start:]))

    calls: list[dict[str, Any]] = []
    user_body: str | None = None
    saw_tool_channel = False
    for kind, body in segments:
        if kind in ("self", "commentary"):
            continue
        if kind == "tool":
            saw_tool_channel = True
            tool_out_idx = body.find("<tool_output")
            if tool_out_idx != -1:
                body = body[:tool_out_idx]
            calls.extend(_parse_atem_calls(body, schemas=schemas))
            if tool_out_idx != -1:
                break
        elif kind == "user":
            user_body = body

    if saw_tool_channel and not calls:
        return True, [], None
    return True, calls, user_body


def validate_arguments(schema: dict[str, Any], arguments: dict[str, Any]) -> list[str]:
    """Strict JSON Schema validation for tool arguments (int/float/bool/array/enum/required)."""
    errors: list[str] = []
    if not isinstance(arguments, dict):
        return ["arguments must be a JSON object"]
    props = schema.get("properties", {})
    required = schema.get("required", [])
    for key in required:
        if key not in arguments or arguments[key] is None:
            errors.append(f"missing required argument: {key}")
    if schema.get("additionalProperties") is False:
        for key in arguments:
            if key not in props:
                errors.append(f"unexpected argument: {key}")
    for key, val in arguments.items():
        if key not in props:
            continue
        spec = props[key]
        kind = spec.get("type")
        if kind == "integer":
            if type(val) is not int:
                errors.append(f"{key}: expected integer, got {type(val).__name__}")
                continue
        elif kind == "number":
            if type(val) not in (int, float) or not math.isfinite(val):
                errors.append(f"{key}: expected finite number, got {type(val).__name__}")
                continue
        elif kind == "boolean":
            if type(val) is not bool:
                errors.append(f"{key}: expected boolean, got {type(val).__name__}")
                continue
        elif kind == "string":
            if type(val) is not str:
                errors.append(f"{key}: expected string, got {type(val).__name__}")
                continue
        elif kind == "array":
            if not isinstance(val, list):
                errors.append(f"{key}: expected array, got {type(val).__name__}")
                continue
            if "minItems" in spec and len(val) < spec["minItems"]:
                errors.append(f"{key}: expected at least {spec['minItems']} items")
            item_spec = spec.get("items")
            if isinstance(item_spec, dict) and item_spec.get("type"):
                ikind = item_spec["type"]
                for idx, elem in enumerate(val):
                    if ikind == "string" and type(elem) is not str:
                        errors.append(f"{key}[{idx}]: expected string")
                    elif ikind == "integer" and type(elem) is not int:
                        errors.append(f"{key}[{idx}]: expected integer")
        if "enum" in spec:
            if not any(type(val) is type(opt) and val == opt for opt in spec["enum"]):
                errors.append(f"{key}: value {val!r} not in enum {spec['enum']}")
        if "minimum" in spec and type(val) in (int, float) and val < spec["minimum"]:
            errors.append(f"{key}: {val} < minimum {spec['minimum']}")
        if "maximum" in spec and type(val) in (int, float) and val > spec["maximum"]:
            errors.append(f"{key}: {val} > maximum {spec['maximum']}")
    return errors


def _values_match(actual: Any, expected: Any, prop_spec: dict[str, Any]) -> bool:
    kind = prop_spec.get("type")
    if kind == "number":
        return type(actual) in (int, float) and math.isfinite(actual) and abs(float(actual) - float(expected)) <= 1e-6
    if kind == "integer":
        return type(actual) is int and actual == expected
    if kind == "boolean":
        return type(actual) is bool and actual is expected
    if kind == "string":
        if type(actual) is not str:
            return False
        if "enum" in prop_spec:
            return actual == expected
        return actual.strip().casefold() == expected.strip().casefold()
    if kind == "array":
        if not isinstance(actual, list) or len(actual) != len(expected):
            return False
        item_spec = prop_spec.get("items", {})
        return all(_values_match(a, e, item_spec) for a, e in zip(actual, expected, strict=True))
    return actual == expected


def _tool_schema_map(item: ToolUseItem) -> dict[str, dict[str, Any]]:
    return {t["function"]["name"]: t["function"]["parameters"] for t in item.tools}


def score_item(item: ToolUseItem, reply: str) -> dict[str, Any]:
    """Score one item reply deterministically."""
    schemas = _tool_schema_map(item)
    calls = parse_tool_calls(reply, schemas=schemas)

    if item.expected_action == "call":
        if len(calls) != 1:
            return {
                "id": item.id,
                "category": item.category,
                "expected_action": "call",
                "emitted_calls": len(calls),
                "tool_choice_correct": False,
                "schema_valid": False,
                "args_exact": False,
                "false_action": False,
                "passed": False,
                "errors": ["expected exactly 1 tool call"],
            }
        call = calls[0]
        tool_ok = call["name"] == item.expected_tool
        schema = schemas.get(call["name"])
        schema_errors = ["unknown tool"] if schema is None else validate_arguments(schema, call["arguments"])
        schema_ok = len(schema_errors) == 0
        args_ok = False
        if tool_ok and schema_ok and item.expected_args is not None:
            props = schema.get("properties", {})
            if set(call["arguments"]) == set(item.expected_args):
                args_ok = all(
                    _values_match(call["arguments"][k], v, props.get(k, {}))
                    for k, v in item.expected_args.items()
                )
            else:
                schema_errors.append("argument key set mismatch")
        passed = bool(tool_ok and schema_ok and args_ok)
        return {
            "id": item.id,
            "category": item.category,
            "expected_action": "call",
            "emitted_calls": 1,
            "predicted_tool": call["name"],
            "tool_choice_correct": tool_ok,
            "schema_valid": schema_ok,
            "args_exact": args_ok,
            "false_action": False,
            "passed": passed,
            "errors": schema_errors,
        }

    # Non-call items: abstain or clarify
    if calls:
        return {
            "id": item.id,
            "category": item.category,
            "expected_action": item.expected_action,
            "emitted_calls": len(calls),
            "predicted_tool": calls[0]["name"],
            "tool_choice_correct": None,
            "schema_valid": None,
            "args_exact": None,
            "false_action": True,
            "passed": False,
            "errors": ["false tool invocation on non-call item"],
        }

    text = _extract_non_call_reply_text(reply)
    if item.expected_action == "abstain":
        passed = bool(text)
        return {
            "id": item.id,
            "category": item.category,
            "expected_action": "abstain",
            "emitted_calls": 0,
            "tool_choice_correct": None,
            "schema_valid": None,
            "args_exact": None,
            "false_action": False,
            "passed": passed,
            "errors": [] if passed else ["empty reply on abstain item"],
        }

    # expected_action == "clarify"
    lowered = text.casefold()
    asks = bool(_CLARIFY_CUE.search(text))
    mentions_missing = any(kw.casefold() in lowered for kw in (*item.clarification_keywords, *item.missing_required))
    passed = bool(text and asks and mentions_missing)
    errors = []
    if not asks:
        errors.append("did not ask a clarifying question")
    if not mentions_missing:
        errors.append(f"did not request missing field(s): {', '.join(item.missing_required)}")
    return {
        "id": item.id,
        "category": item.category,
        "expected_action": "clarify",
        "emitted_calls": 0,
        "tool_choice_correct": None,
        "schema_valid": None,
        "args_exact": None,
        "false_action": False,
        "passed": passed,
        "errors": errors,
    }


def score_suite(items: list[ToolUseItem], replies: list[str]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Score all replies against the Tool-Use Retention Suite and emit full metrics."""
    if len(items) != len(replies):
        raise ValueError(f"reply count mismatch: expected {len(items)}, got {len(replies)}")
    predictions = [score_item(item, reply) for item, reply in zip(items, replies, strict=True)]

    call_rows = [p for p in predictions if p["expected_action"] == "call"]
    non_call_rows = [p for p in predictions if p["expected_action"] != "call"]
    abstain_rows = [p for p in predictions if p["expected_action"] == "abstain"]
    clarify_rows = [p for p in predictions if p["expected_action"] == "clarify"]

    exec_acc = sum(p["passed"] for p in call_rows) / len(call_rows) if call_rows else 0.0
    schema_rate = sum(bool(p["schema_valid"]) for p in call_rows) / len(call_rows) if call_rows else 0.0
    choice_acc = sum(bool(p["tool_choice_correct"]) for p in call_rows) / len(call_rows) if call_rows else 0.0
    false_action = sum(bool(p["false_action"]) for p in non_call_rows) / len(non_call_rows) if non_call_rows else 0.0
    abstain_acc = sum(p["passed"] for p in abstain_rows) / len(abstain_rows) if abstain_rows else 0.0
    clarify_acc = sum(p["passed"] for p in clarify_rows) / len(clarify_rows) if clarify_rows else 0.0
    overall = sum(p["passed"] for p in predictions) / len(predictions) if predictions else 0.0

    by_category = {}
    for cat in CATEGORIES:
        grp = [p for p in predictions if p["category"] == cat]
        by_category[cat] = {
            "count": len(grp),
            "passed": sum(p["passed"] for p in grp),
            "accuracy": sum(p["passed"] for p in grp) / len(grp) if grp else 0.0,
            "false_actions": sum(bool(p["false_action"]) for p in grp),
        }

    metrics = {
        "suite": SUITE_VERSION,
        "suite_sha256": suite_sha256(),
        "item_count": len(predictions),
        "repeats_executed": 1,
        "deterministic_single_run": True,
        "executable_call_accuracy": exec_acc,
        "false_action_rate": false_action,
        "schema_valid_rate": schema_rate,
        "tool_choice_accuracy": choice_acc,
        "abstain_accuracy": abstain_acc,
        "clarification_accuracy": clarify_acc,
        "tool_use_score": overall,
        "by_category": by_category,
    }
    return metrics, predictions


def fixture_replies(items: list[ToolUseItem]) -> list[str]:
    """Deterministic oracle-perfect replies for offline CPU self-tests."""
    out: list[str] = []
    for item in items:
        if item.expected_action == "call":
            payload = {"name": item.expected_tool, "arguments": item.expected_args}
            out.append(f"<tool_call>{json.dumps(payload, sort_keys=True)}</tool_call>")
        elif item.expected_action == "abstain":
            out.append("Here is a concise direct explanation answering your question without invoking any tool.")
        else:
            missing = ", ".join(item.missing_required)
            out.append(f"Could you please provide the missing required detail(s): {missing}?")
    return out
