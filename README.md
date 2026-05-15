# Setup and Installation Guide

## Overview

This project implements an orchestrated agent system for processing support tickets using Groq's LLaMA 3.3 70B model. The system combines two specialized agents to retrieve information and process ticket data.

## Prerequisites

- Python 3.8 or higher
- Groq API key

## Installation

### 1. Clone and Navigate to Project

```bash
cd hackerrank-orchestrate
cd code
```

### 2. Install Dependencies

Install the required Python packages listed in `requirements.txt`:

```bash
pip install -r requirements.txt
```

The following packages will be installed:
- `google-generativeai>=0.5.2` - For generative AI capabilities
- `rank_bm25>=0.2.2` - For BM25 ranking algorithm
- `python-dotenv>=1.0.1` - For environment variable management
- `pandas>=2.2.0` - For data processing

### 3. Configure API Key

Create a `.env` file in the `code/` directory by copying the provided `.env.example`:

```bash
cp .env.example .env
```

Open `.env` and replace `ENTER_YOUR_API_KEY_HERE` with your Groq API key:

```
OPENAI_BASE_URL=https://api.groq.com/openai/v1
OPENAI_API_KEY=your_groq_api_key_here
OPENAI_MODEL_NAME=llama-3.3-70b-versatile
```

## Running the Project

From the `code/` directory, execute the main script:

```bash
python main.py
```

## Project Structure

- **agent.py** - Primary agent for processing and orchestration
- **retriever.py** - Secondary agent for information retrieval
- **main.py** - Entry point for the application
- **requirements.txt** - Project dependencies
- **.env.example** - Template for environment configuration

## Output

Results from the execution are saved to:

```
support_tickets/output.csv
```

Review this file to see the processed output from the agents.

## API Configuration

The project uses the Groq API with the following configuration:
- **Base URL:** `https://api.groq.com/openai/v1`
- **Model:** `llama-3.3-70b-versatile`
- **Authentication:** API key stored in `.env` file

## Troubleshooting

- Ensure your Groq API key is valid and has sufficient quota
- Verify that all dependencies are installed correctly
- Check that the `.env` file is properly configured in the `code/` directory
- Confirm that input data exists in the `support_tickets/` directory



### Result and Certification

Today is 15 May 2026; which is the result declaration of this Hackerrank Orchestrate and the below is my result and certification of Excellence 


**Orchestrate brought together some of the most ambitious builders we've seen - 12,885 registrants from 48 countries, and 24 hours to build a end-to-end AI agent from scratch. Your participation helped make it happen.**


### Link of my Result on Hackerrank Orchestrate Official. 
https://www.hackerrank.com/contests/hackerrank-orchestrate-may26/challenges/support-agent/leaderboard?username=asif_shaik1

### Mail ScreenShot of Result
<img width="850" height="837" alt="{213EBD6D-AB12-480A-83FB-15675B3B30B8}" src="https://github.com/user-attachments/assets/b8e67b15-286a-42d5-84a3-d20a3c5b7c80" />

### Certification Received
<img width="1372" height="970" alt="0" src="https://github.com/user-attachments/assets/ca54c9cc-6c12-4163-bff3-c471b613f51c" />
