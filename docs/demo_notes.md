# Demo Notes

## Recommended Demo Flow

1. Run a supported technical claim:

   ```bash
   python src/main.py "LangGraph is designed for stateful, long-running agent workflows." --search-backend mock
   ```

2. Run a refuted science claim:

   ```bash
   python src/main.py "Solar panels can generate electricity without sunlight at night." --search-backend mock
   ```

3. Run a claim that should be challenged:

   ```bash
   python src/main.py "Wikipedia is always more reliable than official documentation for technical tools." --search-backend mock
   ```

## What To Show

- LangGraph conditional route after `Verdict Judge`
- Evidence budget and environment state
- Evidence ledger with direction and credibility scores
- Prover and Challenger using evidence IDs
- Final Markdown report in `outputs/reports/`
