#!/usr/bin/env python
import os
import sys
from typing import Any

import requests
from dotenv import load_dotenv

from healthcare_hospitality_management_system.crew import (
    HealthcareHospitalityManagementSystemCrew,
)


load_dotenv()

WEBHOOK_URL = os.getenv(
    "WEBHOOK_URL",
    "http://localhost:5678/webhook-test/crewai",
)

DEFAULT_INPUTS = {
    "patient_name": "jairus",
    "patient_age": "18",
    "patient_gender": "male",
    "test_name": "blood",
    "medical_history": "asthma",
    "allergies": "dust",
    "prescribed_medicines": "paracetmol",
    "current_medications": "none",
    "special_instructions": "good luck",
}


def _serialize_result(result: Any) -> dict[str, Any]:
    return {
        "raw": getattr(result, "raw", str(result)),
        "json_dict": getattr(result, "json_dict", None),
        "token_usage": str(getattr(result, "token_usage", "")),
        "tasks_output": [
            {
                "description": getattr(task_output, "description", ""),
                "raw": getattr(task_output, "raw", str(task_output)),
            }
            for task_output in getattr(result, "tasks_output", []) or []
        ],
    }


def send_to_webhook(result: Any, inputs: dict[str, str]) -> None:
    payload = {
        "status": "success",
        "inputs": inputs,
        "result": _serialize_result(result),
    }

    try:
        response = requests.post(WEBHOOK_URL, json=payload, timeout=30)
        response.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(
            f"Failed to send CrewAI output to webhook {WEBHOOK_URL}. "
            "If you are using n8n test webhooks, click 'Execute workflow' "
            "before running this crew."
        ) from exc

    print(f"Webhook sent successfully: {response.status_code}")


def run() -> Any:
    """Run the crew and send the output to the configured webhook."""
    result = HealthcareHospitalityManagementSystemCrew().crew().kickoff(
        inputs=DEFAULT_INPUTS
    )
    send_to_webhook(result, DEFAULT_INPUTS)
    return result


def run_with_trigger() -> Any:
    """Compatibility entry point for pyproject.toml."""
    return run()


def train() -> None:
    """Train the crew for a given number of iterations."""
    try:
        n_iterations = int(sys.argv[1])
        filename = sys.argv[2]
    except (IndexError, ValueError) as exc:
        raise ValueError("Usage: uv run train <n_iterations> <filename>") from exc

    try:
        HealthcareHospitalityManagementSystemCrew().crew().train(
            n_iterations=n_iterations,
            filename=filename,
            inputs=DEFAULT_INPUTS,
        )
    except Exception as exc:
        raise RuntimeError(f"An error occurred while training the crew: {exc}") from exc


def replay() -> None:
    """Replay the crew execution from a specific task."""
    try:
        task_id = sys.argv[1]
    except IndexError as exc:
        raise ValueError("Usage: uv run replay <task_id>") from exc

    try:
        HealthcareHospitalityManagementSystemCrew().crew().replay(task_id=task_id)
    except Exception as exc:
        raise RuntimeError(f"An error occurred while replaying the crew: {exc}") from exc


def test() -> None:
    """Test the crew execution."""
    try:
        n_iterations = int(sys.argv[1])
        eval_llm = sys.argv[2]
    except (IndexError, ValueError) as exc:
        raise ValueError("Usage: uv run test <n_iterations> <eval_llm>") from exc

    try:
        HealthcareHospitalityManagementSystemCrew().crew().test(
            n_iterations=n_iterations,
            eval_llm=eval_llm,
            inputs=DEFAULT_INPUTS,
        )
    except Exception as exc:
        raise RuntimeError(f"An error occurred while testing the crew: {exc}") from exc


if __name__ == "__main__":
    commands = {
        "run": run,
        "train": train,
        "replay": replay,
        "test": test,
        "run_with_trigger": run_with_trigger,
    }

    if len(sys.argv) < 2 or sys.argv[1] not in commands:
        print("Usage: python -m healthcare_hospitality_management_system.main <command>")
        print(f"Available commands: {', '.join(commands)}")
        sys.exit(1)

    command = sys.argv[1]
    sys.argv = [sys.argv[0], *sys.argv[2:]]
    commands[command]()
