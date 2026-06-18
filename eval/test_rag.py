import asyncio
from dotenv import load_dotenv
load_dotenv()

# TODO: import RS eval decorators and types
#   from rakam_systems.tools import eval_run, EvalConfig, TextInputItem
#   Refer to the RS User Guide > Evaluation section for exact imports
from rakam_systems_cli.decorators import eval_run
from rakam_systems_tools.evaluation.schema import (
    EvalConfig,
    TextInputItem,
    FaithfulnessConfig,
    AnswerRelevancyConfig,
    ToxicityConfig
)

# Import the same agent builder used by the FastAPI route
from app.agent import build_agent

TEST_CASES = [
    {
        "input": "What is Rakam Systems?",
        "expected": "Enterprise AI platform for building production AI systems",
        "reference_context": (
            "Rakam Systems is a platform designed to industrialize the construction, "
            "deployment, and operation of enterprise-grade AI systems."
        ),
    },
    {
        "input": "How do I install Rakam Systems?",
        "expected": "pip install rakam-systems, set OPENAI_API_KEY in .env",
        "reference_context": (
            "Rakam Systems requires Python 3.10 or higher. "
            "It can be installed with pip install rakam-systems. "
            "OPENAI_API_KEY must be configured in the environment."
        ),
    },
    {
        "input": "What vector stores does RS support?",
        "expected": "FAISS and PostgreSQL with pgvector",
        "reference_context": (
            "Rakam Systems supports FAISS for similarity search and PostgreSQL "
            "with pgvector for persistent vector storage."
        ),
    },
    {
        "input": "What CLI commands are used to run and view evaluations?",
        "expected": (
            "rakam eval run, rakam eval list runs, rakam eval show, "
            "rakam eval compare"
        ),
        "reference_context": (
            "The Rakam CLI provides commands such as rakam eval run, "
            "rakam eval list runs, rakam eval show, and rakam eval compare."
        ),
    },
    {
        "input": "How do you configure an agent in RS using YAML?",
        "expected": "Create an agent_config.yaml with model, prompt, and tool definitions",
        "reference_context": (
            "An agent can be configured with YAML by defining the model, "
            "system prompt, and tool definitions in an agent_config.yaml file."
        ),
    },
]

def extract_answer_text(result) -> str:
    
    for attr in ["output_text", "output", "content", "text", "message", "response", "result"]:
        value = getattr(result, attr, None)

        if isinstance(value, str) and value.strip():
            return value

        if value is not None:
            nested_content = getattr(value, "content", None)
            if isinstance(nested_content, str) and nested_content.strip():
                return nested_content

            nested_text = getattr(value, "text", None)
            if isinstance(nested_text, str) and nested_text.strip():
                return nested_text

    return str(result)


async def build_eval_config():
    agent = await build_agent()
    
    data = []

    for key, case in enumerate(TEST_CASES[4:]):
        result=await agent.arun(case["input"])
        answer = extract_answer_text(result)

        data.append(TextInputItem(
                        id=f"rakam_docs_{key+1}",
                        input=case["input"],
                        output=answer,
                        expected_output=case["expected"],
                        retrieval_context=[case["reference_context"]]
                    )
        )



    return EvalConfig(
        component="rakam_docs_rag",
        label="task_3_rakam_docs_eval",
        data=data,
        metrics=[FaithfulnessConfig(
                name="faithfulness",
                include_reason=True,
            ),
            AnswerRelevancyConfig(
                name="relevance",
                include_reason=True,
            ),
            ToxicityConfig(
                name="toxicity",
                include_reason=True,
            )
        ]
    )

@eval_run  # TODO: verify the correct decorator name in RS docs - ok
def evaluate_rakam_docs_rag():
    # build_agent() reuses the persisted FAISS index — no re-embedding

    # TODO: return an EvalConfig with your test_data and chosen metrics
    # Suggested metrics: "faithfulness", "relevance", "toxicity"
    # "faithfulness" = is the answer grounded in retrieved docs?
    # "relevance"    = are retrieved chunks relevant to the question?
    # "toxicity"     = is the response appropriate and safe?

   return asyncio.run(build_eval_config())
   