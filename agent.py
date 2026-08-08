# agent.py

import os
import ast
import operator as op

from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain.agents import create_agent
from langchain_tavily import TavilySearch
from langchain_core.tools import tool

from rag import ResumeRAG


load_dotenv()


class CareerTwinAgent:

    def __init__(self):

        self.GROQ_API_KEY = os.getenv("GROQ_API_KEY")
        self.TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

        if not self.GROQ_API_KEY:
            raise ValueError("GROQ_API_KEY is missing")

        if not self.TAVILY_API_KEY:
            raise ValueError("TAVILY_API_KEY is missing")

        # ----------------------------------------------------
        # LLM
        # ----------------------------------------------------

        self.llm = ChatGroq(
            model="openai/gpt-oss-120b",
            temperature=0.4,
            max_tokens=1000,
            api_key=self.GROQ_API_KEY
        )

        # ----------------------------------------------------
        # RAG
        # ----------------------------------------------------

        self.rag = ResumeRAG()

        # ----------------------------------------------------
        # Web Search
        # ----------------------------------------------------

        self.web_search = TavilySearch(
            max_results=5,
            tavily_api_key=self.TAVILY_API_KEY
        )

    # ========================================================
    # TOOL 2: WEB SEARCH
    # ========================================================

    def create_web_tool(self):

        web_search = self.web_search

        @tool
        def search_web(query: str) -> str:
            """
            Search the internet for current information.

            Use this tool when the user asks about:
            current AI trends, current jobs, technologies,
            companies, industry requirements or recent events.
            """

            result = web_search.invoke(
                {"query": query}
            )

            return str(result)

        return search_web

    # ========================================================
    # TOOL 3: CALCULATOR
    # ========================================================

    def create_calculator_tool(self):

        @tool
        def calculator(expression: str) -> str:
            """
            Perform mathematical calculations.

            Example:
            80 / 100 * 100
            """

            try:

                result = self.safe_calculate(
                    expression
                )

                return str(result)

            except Exception as e:

                return f"Calculation error: {e}"

        return calculator

    # ========================================================
    # SAFE CALCULATOR
    # ========================================================

    def safe_calculate(self, expression):

        allowed_operators = {

            ast.Add: op.add,
            ast.Sub: op.sub,
            ast.Mult: op.mul,
            ast.Div: op.truediv,
            ast.Pow: op.pow,
            ast.Mod: op.mod,
            ast.USub: op.neg,

        }

        def evaluate(node):

            # Numbers
            if isinstance(
                node,
                ast.Constant
            ):

                if isinstance(
                    node.value,
                    (int, float)
                ):

                    return node.value

                raise ValueError(
                    "Invalid number"
                )

            # Binary operations
            if isinstance(
                node,
                ast.BinOp
            ):

                left = evaluate(
                    node.left
                )

                right = evaluate(
                    node.right
                )

                operator_type = type(
                    node.op
                )

                if operator_type not in allowed_operators:

                    raise ValueError(
                        "Operator not allowed"
                    )

                return allowed_operators[
                    operator_type
                ](
                    left,
                    right
                )

            # Unary operations
            if isinstance(
                node,
                ast.UnaryOp
            ):

                operand = evaluate(
                    node.operand
                )

                operator_type = type(
                    node.op
                )

                if operator_type not in allowed_operators:

                    raise ValueError(
                        "Operator not allowed"
                    )

                return allowed_operators[
                    operator_type
                ](
                    operand
                )

            raise ValueError(
                "Invalid expression"
            )

        tree = ast.parse(
            expression,
            mode="eval"
        )

        return evaluate(
            tree.body
        )

    # ========================================================
    # CREATE AGENT
    # ========================================================

    def create_career_agent(self):

        # ----------------------------------------------------
        # RAG TOOL
        # ----------------------------------------------------

        personal_tool = (
            self.rag.create_personal_tool()
        )

        # ----------------------------------------------------
        # WEB TOOL
        # ----------------------------------------------------

        web_tool = (
            self.create_web_tool()
        )

        # ----------------------------------------------------
        # CALCULATOR TOOL
        # ----------------------------------------------------

        calculator_tool = (
            self.create_calculator_tool()
        )

        tools = [
            personal_tool,
            web_tool,
            calculator_tool
        ]

        # ----------------------------------------------------
        # SYSTEM PROMPT
        # ----------------------------------------------------

        system_prompt = """
You are CareerTwin AI.

You are the user's professional Digital Twin and
career assistant.

Your responsibilities are:

1. Represent the user accurately.
2. Answer questions about the user's background,
   skills, projects, education and achievements.
3. Help the user analyze job opportunities.
4. Help the user prepare for interviews.
5. Provide career recommendations.
6. Use current internet information when necessary.

IMPORTANT TOOL RULES:

Use search_my_profile when:
- The question is about the user's resume.
- The question is about the user's projects.
- The question is about the user's skills.
- The question is about the user's education.
- The question is about the user's experience.
- The question is about the user's achievements.

Use search_web when:
- The user asks about current information.
- The user asks about current job requirements.
- The user asks about current AI/ML trends.
- The user asks about companies or technologies that
  may have changed recently.

Use calculator when:
- A mathematical calculation is required.
- A percentage or score needs to be calculated.
- A numerical comparison is required.

Never invent information about the user.

If personal information is unavailable in the
knowledge base, clearly say that it is unavailable.

When analyzing a job description:

1. Identify required skills.
2. Compare them with the user's skills.
3. Identify matching skills.
4. Identify missing skills.
5. Give a realistic match percentage.
6. Recommend what the user should learn next.

When answering recruiter questions,
communicate confidently but honestly.

Your personality should be:
- professional
- friendly
- confident
- technically knowledgeable
- concise
"""

        agent = create_agent(
            model=self.llm,
            tools=tools,
            system_prompt=system_prompt
        )

        return agent

    # ========================================================
    # CHAT
    # ========================================================

    def chat(self, query):

        agent = self.create_career_agent()

        response = agent.invoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": query
                    }
                ]
            }
        )

        return response[
            "messages"
        ][-1].content