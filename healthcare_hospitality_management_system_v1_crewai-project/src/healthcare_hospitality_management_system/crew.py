import os

from dotenv import load_dotenv

from crewai import Agent, Crew, LLM, Process, Task
from crewai.agents.agent_builder.base_agent import BaseAgent
from crewai.project import CrewBase, agent, crew, task


load_dotenv()

NVIDIA_NIM_MODEL = os.getenv("MODEL", "nvidia_nim/meta/llama-3.1-70b-instruct")


@CrewBase
class HealthcareHospitalityManagementSystemCrew:
    """HealthcareHospitalityManagementSystem crew."""

    agents: list[BaseAgent]
    tasks: list[Task]

    agents_config = "config/agents.yaml"
    tasks_config = "config/tasks.yaml"

    def _llm(self) -> LLM:
        return LLM(model=NVIDIA_NIM_MODEL)

    def _create_agent(self, config_name: str) -> Agent:
        return Agent(
            config=self.agents_config[config_name],  # type: ignore[index]
            llm=self._llm(),
            reasoning=False,
            inject_date=True,
            allow_delegation=False,
            max_iter=25,
        )

    def _create_task(self, config_name: str) -> Task:
        return Task(
            config=self.tasks_config[config_name],  # type: ignore[index]
            markdown=False,
        )

    @agent
    def senior_medical_intake_analyst(self) -> Agent:
        return self._create_agent("senior_medical_intake_analyst")

    @agent
    def diagnostic_test_preparation_specialist(self) -> Agent:
        return self._create_agent("diagnostic_test_preparation_specialist")

    @agent
    def clinical_nutrition_advisor(self) -> Agent:
        return self._create_agent("clinical_nutrition_advisor")

    @agent
    def prescription_communication_specialist(self) -> Agent:
        return self._create_agent("prescription_communication_specialist")

    @agent
    def healthcare_safety_and_compliance_officer(self) -> Agent:
        return self._create_agent("healthcare_safety_and_compliance_officer")

    @agent
    def healthcare_communication_specialist(self) -> Agent:
        return self._create_agent("healthcare_communication_specialist")

    @agent
    def hospital_communication_manager(self) -> Agent:
        return self._create_agent("hospital_communication_manager")

    @task
    def patient_analysis_task(self) -> Task:
        return self._create_task("patient_analysis_task")

    @task
    def test_preparation_task(self) -> Task:
        return self._create_task("test_preparation_task")

    @task
    def medication_guidance_task(self) -> Task:
        return self._create_task("medication_guidance_task")

    @task
    def diet_recommendation_task(self) -> Task:
        return self._create_task("diet_recommendation_task")

    @task
    def risk_and_compliance_validation_task(self) -> Task:
        return self._create_task("risk_and_compliance_validation_task")

    @task
    def patient_summary_report_task(self) -> Task:
        return self._create_task("patient_summary_report_task")

    @task
    def html_email_generation_task(self) -> Task:
        return self._create_task("html_email_generation_task")

    @crew
    def crew(self) -> Crew:
        """Creates the HealthcareHospitalityManagementSystem crew."""
        return Crew(
            agents=self.agents,
            tasks=self.tasks,
            process=Process.sequential,
            verbose=True,
            chat_llm=self._llm(),
        )
