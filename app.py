# app.py

import gradio as gr

from agent import CareerTwinAgent


# ============================================================
# CREATE AGENT
# ============================================================

app = CareerTwinAgent()


# ============================================================
# PROCESS KNOWLEDGE BASE
# ============================================================

# Run this when you add/update documents
app.rag.process_documents()


# ============================================================
# GRADIO UI
# ============================================================

def respond(message):

    try:

        return app.chat(
            message
        )

    except Exception as e:

        return (
            "Something went wrong:\n\n"
            + str(e)
        )


demo = gr.Interface(

    fn=respond,

    inputs=gr.Textbox(
        label="Ask CareerTwin AI",
        placeholder=(
            "Example: What are my strongest "
            "AI/ML skills?"
        ),
        lines=3
    ),

    outputs=gr.Textbox(
        label="CareerTwin Response",
        lines=15
    ),

    title="🚀 CareerTwin AI",

    description=(
        "Your professional Digital Twin "
        "powered by RAG, LangChain and AI tools."
    ),

    examples=[
        [
            "Tell me about yourself."
        ],
        [
            "What projects have I worked on?"
        ],
        [
            "What are my strongest technical skills?"
        ],
        [
            "What should I improve for an AI Engineer role?"
        ],
        [
            "Calculate 81.1 / 100 * 100"
        ],
        [
            "What are the current important skills "
            "for AI engineers?"
        ]
    ]
)


# ============================================================
# START APPLICATION
# ============================================================

if __name__ == "__main__":

    demo.launch(
        share=True
    )