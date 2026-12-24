
# TicketPilot - AI Support Ticket Triage Agent

## Project Overview
TicketPilot is an AI-powered customer support ticket triage agent built using Python and Google Gemini.

It automatically processes customer support tickets, classifies issues, retrieves order and customer information, and generates helpful responses.

## Features
- AI-powered ticket classification
- Order status lookup
- Customer information lookup
- Refund eligibility checking
- Policy-based response generation
- Retrieval-Augmented Generation (RAG)
- Semantic search using Gemini embeddings
- Embedding caching
- Policy source citations

## Week 3 - RAG Implementation

The RAG system retrieves relevant information from company policy documents before generating customer support responses.

### Policy Documents
- refund_policy.txt
- shipping_policy.txt
- return_policy.txt
- escalation_policy.txt

### RAG Workflow
1. Load policy documents.
2. Split documents into chunks.
3. Generate Gemini embeddings.
4. Store embeddings in a JSON cache.
5. Convert customer questions into embeddings.
6. Calculate cosine similarity.
7. Retrieve relevant policy chunks.
8. Generate policy-grounded responses with source citations.

## Technologies Used
- Python
- Google Gemini API
- Gemini Embeddings
- Retrieval-Augmented Generation (RAG)
- JSON
- python-dotenv

## Project Structure

```text
TicketPilot-AI-Agent/
├── main.py
├── policy_rag.py
├── tickets.json
├── requirements.txt
├── README.md
└── policies/
    ├── refund_policy.txt
    ├── shipping_policy.txt
    ├── return_policy.txt
    └── escalation_policy.txt
```

## Installation

Install dependencies:

```bash
pip install -r requirements.txt
```

Create a `.env` file and add your Gemini API key:

```text
GEMINI_API_KEY=your_api_key_here
```

## Run the Project

Test policy retrieval:

```bash
python policy_rag.py
```

Run the AI support ticket agent:

```bash
python main.py
```

## Security
API keys are stored in the `.env` file.
Never upload `.env` to GitHub.

## Project Status
Week 3: RAG-based policy retrieval successfully integrated with the TicketPilot AI Support Ticket Triage Agent.

