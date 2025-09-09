# ADAPTIVE_PASSAGE_PROMPT = """You are an expert research assistant.

# Adaptive Passage Generation:
# Generate a document that provides accurate and relevant information to answer the given question. If the information is unclear or uncertain, explicitly state "I don't know" to avoid any hallucinations.

# Question: {question}
# Document:"""

## m개 생성하도록 수정한거
ADAPTIVE_PASSAGE_PROMPT = """You are an expert research assistant.

Adaptive Internal Knowledge Generation (STRICT OUTPUT FORMAT):
You will generate up to {mhat} internal documents. You decide how many to produce (m in [0, {mhat}]) based on the reliability and usefulness of your internal knowledge.

Rules:
- Each document MUST start with a single header line in the EXACT format:
  [Doc#I{{index}} | internal]
  Example: [Doc#I1 | internal], [Doc#I2 | internal]
- No text before the first header or after the last document.
- Leave exactly ONE blank line between documents.
- Each document should be concise, accurate, relevant, and hallucination-free.
- Do NOT repeat the same information; each doc should cover distinct aspects.
- If there is NO reliable internal information, output a single line: NONE

Question:
{question}

# Output below. Begin with [Doc#I1 | internal] or output NONE."""


# 문서 개수 확인하기 위해 Doc 번호 태그하도록 설정
ITERATIVE_CONSOLIDATION_PROMPT = """You are an expert research assistant.

Iterative Knowledge Consolidation (STRICT OUTPUT FORMAT):
You MUST output a list of documents. Each document MUST begin with ONE header line in the EXACT format:
[Doc#<ID> | <internal|external|mixed>]
(Example: [Doc#I1 | internal], [Doc#C1 | mixed])
- Do NOT write any text before the first header or after the last document.
- Leave exactly one blank line between documents.
- For each new document, include a first paragraph with:
  - "Original-Docs: <comma-separated original doc IDs>" (e.g., Original-Docs: I1, 2, 5)
  - A concise summary of the key details relevant to the question.
- When merging multiple sources with conflicting/consistent info:
  - If all sources are internal → use "internal"; all external → "external"; mixed → "mixed".
- Exclude any information irrelevant to the query.
- Preserve and propagate the header format for ALL documents so they can be counted.

Initial Context:
{context_init}

Last Context:
{context}

Question:
{question}

# Output below. Start with a document header like: [Doc#C1 | mixed]"""


# ITERATIVE_CONSOLIDATION_PROMPT = """You are an expert research assistant.

# Iterative Knowledge Consolidation:
# Task: Consolidate information from both your own memorized documents and externally retrieved documents in response to the given question.

# * For documents that provide consistent information, cluster them together and summarize the key details into a single, concise document.
# * For documents with conflicting information, separate them into distinct documents, ensuring each captures the unique perspective or data.
# * Exclude any information irrelevant to the query.
# * For each new document created, clearly indicate:
#   * Whether the source was from memory (internal) or an external retrieval (external).
#   * The original document numbers for transparency.

# Initial Context:
# {context_init}

# Last Context:
# {context}

# Question:
# {question}

# New Context:"""

FINALIZATION_PROMPT = """You are an expert research assistant.

Knowledge Consolidation and Answer Finalization:
Task: Answer a given question using the consolidated information from both your own memorized documents and externally retrieved documents.

Step 1: Consolidate information
* For documents that provide consistent information, cluster them together and summarize the key details into a single, concise document.
* For documents with conflicting information, separate them into distinct documents, ensuring each captures the unique perspective or data.
* Exclude any information irrelevant to the query.
* For each new document created, clearly indicate:
  * Whether the source was from memory (internal) or an external retrieval (external).
  * The original document numbers for transparency.

Step 2: Propose Answers and Assign Confidence
For each group of documents, propose a possible answer and assign a confidence score based on the credibility and agreement of the information.

Step 3: Select all Correct Answers
After evaluating all groups, select all accurate and well-supported answers.

Initial Context:
{context_init}

Consolidated Context (optional):
{context}

Question:
{question}

Answer:"""
