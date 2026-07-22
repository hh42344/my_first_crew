from crewai import Agent, Crew, Process, Task
from crewai.project import CrewBase, agent, crew, task
from crewai.agents.agent_builder.base_agent import BaseAgent

from .tools.custom_tool import get_weather_tool, get_history_tool, clean_data_tool, detect_issues_tool, fix_issues_tool, generate_report_tool, analyze_data_type_tool, smart_impute_tool, generate_smart_report_tool, detect_outliers_tool, handle_outliers_tool, generate_outlier_report_tool


@CrewBase
class MyFirstCrew():
    """MyFirstCrew crew"""

    agents: list[BaseAgent]
    tasks: list[Task]

    @agent
    def researcher(self) -> Agent:
        return Agent(
            config=self.agents_config['researcher'], # type: ignore[index]
            tools=[
                get_weather_tool, 
                get_history_tool, 
                clean_data_tool, 
                detect_issues_tool, 
                fix_issues_tool, 
                generate_report_tool,
                analyze_data_type_tool,
                smart_impute_tool,
                generate_smart_report_tool,
                detect_outliers_tool,
                handle_outliers_tool,
                generate_outlier_report_tool
            ],
            verbose=True
        )

    @agent
    def reporting_analyst(self) -> Agent:
        return Agent(
            config=self.agents_config['reporting_analyst'], # type: ignore[index]
            verbose=True
        )

    @task
    def research_task(self) -> Task:
        return Task(
            config=self.tasks_config['research_task'], # type: ignore[index]
        )

    @task
    def reporting_task(self) -> Task:
        return Task(
            config=self.tasks_config['reporting_task'], # type: ignore[index]
            output_file='report.md'
        )

    @crew
    def crew(self) -> Crew:
        """Creates the MyFirstCrew crew"""
        return Crew(
            agents=self.agents,
            tasks=self.tasks,
            process=Process.sequential,
            verbose=True,
        )
