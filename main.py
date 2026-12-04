import asyncio
import os
from pathlib import Path

from agents import Agent, ModelSettings, OpenAIChatCompletionsModel, Runner, trace
from dotenv import load_dotenv
from openai import AsyncOpenAI
from pydantic import BaseModel, Field


class StartupReport(BaseModel):
    """Structured assessment of a US AI startup opportunity."""

    startup_name: str
    problem: str
    solution: str
    target_audience: str

    market_opportunity: str
    market_validation: str

    competitors: list[str]
    competitive_advantage: str

    revenue_model: str
    predicted_outcome: str

    score: float = Field(
        ge=0,
        le=10,
        description="Startup opportunity score out of 10"
    )

    research_date: str


async def main() -> None:
    """Run the market and competitor agents through the startup orchestrator."""
    load_dotenv(Path(__file__).with_name(".env"))
    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not api_key or api_key == "your_openrouter_api_key":
        raise SystemExit("Set OPENROUTER_API_KEY before running the project.")

    async with AsyncOpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    ) as client:
        nvidia_ultra = OpenAIChatCompletionsModel(
            openai_client=client,
            model="nvidia/nemotron-3-ultra-550b-a55b:free"
        )

        nvidia_super = OpenAIChatCompletionsModel(
            openai_client=client,
            model="nvidia/nemotron-3.5-super-vl:free"
        )

        class StartupReport(BaseModel):

            startup_name: str
            problem: str
            solution: str
            target_audience: str

            market_opportunity: str
            market_validation: str

            competitors: list[str]
            competitive_advantage: str

            revenue_model: str
            predicted_outcome: str

            score: float = Field(
                ge=0,
                le=10,
                description="Startup opportunity score out of 10"
            )

            research_date: str

        market_agent = Agent(
            name="Market Research Agent",

            instructions="""
            You are a US market research specialist.

            Your responsibility:

            1. Identify emerging AI market opportunities.
            2. Find problems faced by US businesses.
            3. Identify underserved niches.
            4. Explain the demand for the proposed solution.
            5. Identify potential target customers.
            6. Suggest one promising AI startup opportunity.

            Do not invent market statistics.
            Clearly distinguish assumptions from verified facts.

            Return detailed research findings.
            """,

            model=nvidia_ultra
        )

        competitor_agent = Agent(
            name="Competitor Research Agent",

            instructions="""
            You are a US AI startup competitor analyst.

            Your responsibility:

            1. Analyze the startup opportunity provided.
            2. Identify existing competitors.
            3. Explain their products and services.
            4. Identify gaps in their offerings.
            5. Identify possible competitive advantages.
            6. Suggest a realistic revenue model.

            Do not invent competitor names or pricing.
            Clearly mention when information is unverified.

            Return detailed competitor research findings.
            """,

            model=nvidia_super
        )

        market_research_tool = market_agent.as_tool(
            tool_name="research_us_market",
            tool_description="""
            Research the US market, identify AI startup
            opportunities, customer problems and demand.
            """
        )


        competitor_research_tool = competitor_agent.as_tool(
            tool_name="research_competitors",
            tool_description="""
            Research competitors, competitive advantages,
            market gaps and potential revenue models.
            """
        )

        orchestrator = Agent(
            name="US Startup Research Orchestrator",

            instructions="""
            You are an expert AI startup research orchestrator.

            Your task is to identify a promising AI startup
            opportunity in the US market.

            Follow this workflow:

            STEP 1:
            Call research_us_market to identify a promising
            startup opportunity.

            STEP 2:
            Take the opportunity identified by the market
            research agent and pass it to research_competitors.

            STEP 3:
            Analyze the findings from both agents.

            STEP 4:
            Generate a comprehensive startup report.

            IMPORTANT:
            - Do not skip either research tool.
            - Do not invent market validation.
            - Distinguish verified facts from assumptions.
            - Provide a realistic business opportunity score.
            - Include the current research date.
            """,

            model=nvidia_ultra,

            tools=[
                market_research_tool,
                competitor_research_tool
            ],

            output_type=StartupReport,

            model_settings=ModelSettings(
                tool_choice="required"
            )
        )

        research_prompt = """
        Identify one promising AI startup opportunity
        for the US market.

        Focus on:
        - Underserved business niches
        - Real customer problems
        - AI-based solutions
        - Revenue potential
        - Market demand
        - Competitive advantage

        Research the opportunity and generate
        a structured startup report.
        """

        with trace("US AI Startup Research"):
            result = await Runner.run(
                orchestrator,
                input=research_prompt
            )
            print(result.final_output.model_dump_json(indent=2))


if __name__ == "__main__":
    asyncio.run(main())
