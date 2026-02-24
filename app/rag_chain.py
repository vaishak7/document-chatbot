from app.llm import get_llm


def generate_answer(query, documents):
    """
    Generate a strict extractive answer from resume context.
    """

    llm = get_llm()

    # Combine retrieved chunks
    context = "\n\n".join([doc.page_content for doc in documents])

    # STRICT extraction prompt
    prompt = f"""
You are an information extraction system.

Your task is to extract the exact answer from the resume context.

STRICT RULES:
- Return ONLY the exact phrase found in the resume.
- Do NOT summarize.
- Do NOT explain.
- Do NOT add extra words.
- Do NOT guess.
- If answer is not present exactly, return: Not found in resume.

Resume Context:
{context}

Question:
{query}

Extracted Answer:
"""

    response = llm(
        prompt,
        max_new_tokens=80,
        do_sample=False,
        temperature=0.0
    )

    generated_text = response[0]["generated_text"]

    # Clean post-processing (important)
    answer = generated_text.strip()

    # Remove prompt echo if model repeats it
    if "Extracted Answer:" in answer:
        answer = answer.split("Extracted Answer:")[-1].strip()

    return answer