// Captured from `python -m offerpilot demo --pipeline v2` (synthetic postings,
// recorded model answers).
window.DEMO_DATA = {
 "queue": {
  "items": [
   {
    "job_version_id": 1,
    "title": "AI Engineering Intern",
    "company_id": "examplecorp",
    "location": "Remote",
    "total_score": 89,
    "url": "https://example.invalid/jobs/demo-1",
    "has_brief": true
   },
   {
    "job_version_id": 6,
    "title": "Machine Learning Intern",
    "company_id": "examplecorp",
    "location": "Remote",
    "total_score": 86,
    "url": "https://example.invalid/jobs/demo-6",
    "has_brief": true
   },
   {
    "job_version_id": 4,
    "title": "Software Engineer, Internal Tools",
    "company_id": "samplestartup",
    "location": "New York, NY",
    "total_score": 77,
    "url": "https://example.invalid/jobs/demo-4",
    "has_brief": true
   }
  ]
 },
 "items": {
  "1": {
   "job_version_id": 1,
   "status": "pending_review",
   "total_score": 89,
   "eligibility_unresolved": false,
   "warnings": [],
   "match": {
    "eligibility": "pass",
    "eligibility_reasons": [
     "Internship open to 2029 graduates; remote friendly."
    ],
    "eligibility_evidence_excerpt": null,
    "eligibility_conflict_type": null,
    "skills_score": 27,
    "project_score": 18,
    "domain_score": 13,
    "seniority_score": 13,
    "preference_score": 18,
    "evidence": [
     {
      "source_id": "pathpilot",
      "section": "projects",
      "supporting_text": "LLM-powered course planner with structured outputs and fallbacks."
     },
     {
      "source_id": "invoice_tool",
      "section": "projects",
      "supporting_text": "Batch OCR pipeline turning scanned invoices into spreadsheets."
     }
    ],
    "gaps": [
     "No production experience running evaluation harnesses."
    ],
    "uncertainties": [],
    "confidence": 0.86
   },
   "brief": {
    "why_it_fits": "The role is agent tooling with structured outputs and evals, which is exactly what PathPilot exercised end to end.",
    "cited_evidence": [
     {
      "source_id": "pathpilot",
      "section": "projects",
      "supporting_text": "LLM-powered course planner with structured outputs and fallbacks."
     }
    ],
    "main_gaps": [
     "No production experience running evaluation harnesses."
    ],
    "resume_bullets_to_emphasize": [
     "Built PathPilot, an LLM course planner with structured outputs and deterministic fallbacks.",
     "Shipped a batch OCR pipeline that turned scanned invoices into spreadsheets."
    ],
    "talking_points": [
     {
      "theme": "why_this_role",
      "point": "The posting names evaluation harnesses, which is the part of PathPilot I found hardest and most interesting.",
      "evidence_source_id": "pathpilot",
      "generic": true
     },
     {
      "theme": "relevant_project",
      "point": "PathPilot: structured outputs plus a fallback path for when the reply did not parse.",
      "evidence_source_id": "pathpilot",
      "generic": true
     },
     {
      "theme": "main_strength",
      "point": "Turning a flaky model call into a system with defined failure modes.",
      "evidence_source_id": "invoice_tool",
      "generic": true
     },
     {
      "theme": "gap_to_address",
      "point": "I have not run an evaluation harness against a live model; I would want to pair on that early.",
      "evidence_source_id": "pathpilot",
      "generic": true
     }
    ],
    "outreach_paragraph": null
   },
   "brief_is_edited": false,
   "job": {
    "title": "AI Engineering Intern",
    "location": "Remote",
    "company_id": "examplecorp",
    "url": "https://example.invalid/jobs/demo-1",
    "description_text": "SYNTHETIC DEMO POSTING. ExampleCorp is hiring an AI Engineering Intern to build agent tooling in Python. You will work on LLM structured outputs, evaluation harnesses, and FastAPI services. Open to students graduating in 2029. Pay: $32 - $45 per hour. Remote friendly."
   }
  },
  "4": {
   "job_version_id": 4,
   "status": "pending_review",
   "total_score": 77,
   "eligibility_unresolved": true,
   "warnings": [],
   "match": {
    "eligibility": "unknown",
    "eligibility_reasons": [
     "Posting does not state eligibility or compensation; onsite expectations are ambiguous."
    ],
    "eligibility_evidence_excerpt": null,
    "eligibility_conflict_type": null,
    "skills_score": 24,
    "project_score": 16,
    "domain_score": 11,
    "seniority_score": 12,
    "preference_score": 14,
    "evidence": [
     {
      "source_id": "duckswap",
      "section": "projects",
      "supporting_text": "Campus marketplace web app with auth and image uploads."
     }
    ],
    "gaps": [
     "Unclear whether the role is open to interns."
    ],
    "uncertainties": [
     "Onsite vs remote is stated both ways in the posting."
    ],
    "confidence": 0.55
   },
   "brief": {
    "why_it_fits": "Internal tooling in Python and TypeScript maps directly onto DuckSwap, which was a full-stack build with auth.",
    "cited_evidence": [
     {
      "source_id": "duckswap",
      "section": "projects",
      "supporting_text": "Campus marketplace web app with auth and image uploads."
     }
    ],
    "main_gaps": [
     "Unclear whether the role is open to interns."
    ],
    "resume_bullets_to_emphasize": [
     "Built DuckSwap, a campus marketplace with authentication and image uploads."
    ],
    "talking_points": [
     {
      "theme": "why_this_role",
      "point": "Small-team internal tooling means owning a feature end to end, which is how DuckSwap was built.",
      "evidence_source_id": "duckswap",
      "generic": true
     },
     {
      "theme": "relevant_project",
      "point": "DuckSwap: auth, uploads, and the boring reliability work around them.",
      "evidence_source_id": "duckswap",
      "generic": true
     },
     {
      "theme": "main_strength",
      "point": "Comfortable across Python and TypeScript in the same week.",
      "evidence_source_id": "duckswap",
      "generic": true
     },
     {
      "theme": "gap_to_address",
      "point": "I would ask up front whether this req is open to a current student.",
      "evidence_source_id": "duckswap",
      "generic": true
     }
    ],
    "outreach_paragraph": null
   },
   "brief_is_edited": false,
   "job": {
    "title": "Software Engineer, Internal Tools",
    "location": "New York, NY",
    "company_id": "samplestartup",
    "url": "https://example.invalid/jobs/demo-4",
    "description_text": "SYNTHETIC DEMO POSTING. Build internal tooling in Python and TypeScript. The team is small and scrappy. Compensation and eligibility details are handled case by case; reach out to discuss. Some onsite collaboration expected, and we are also open to remote."
   }
  },
  "6": {
   "job_version_id": 6,
   "status": "pending_review",
   "total_score": 86,
   "eligibility_unresolved": false,
   "warnings": [
    {
     "source": "prefilter",
     "kind": "graduation_window",
     "reason": "window 2028-2028 excludes 2029",
     "quote": "Candidates must be graduating in 2028"
    },
    {
     "source": "model",
     "kind": "graduation_year",
     "reason": "The posting asks for 2028 graduates and the candidate graduates in 2029.",
     "quote": "Candidates must be graduating in 2028"
    }
   ],
   "match": {
    "eligibility": "fail",
    "eligibility_reasons": [
     "The posting asks for 2028 graduates and the candidate graduates in 2029."
    ],
    "eligibility_evidence_excerpt": "Candidates must be graduating in 2028",
    "eligibility_conflict_type": "graduation_year",
    "skills_score": 26,
    "project_score": 17,
    "domain_score": 13,
    "seniority_score": 13,
    "preference_score": 17,
    "evidence": [
     {
      "source_id": "pathpilot",
      "section": "projects",
      "supporting_text": "LLM-powered course planner with structured outputs and fallbacks."
     }
    ],
    "gaps": [
     "No evaluation tooling built for a team before."
    ],
    "uncertainties": [
     "Whether the 2028 graduation year is a hard requirement."
    ],
    "confidence": 0.8
   },
   "brief": {
    "why_it_fits": "The role is LLM evaluation tooling in Python and FastAPI, which is the stack PathPilot was built on.",
    "cited_evidence": [
     {
      "source_id": "pathpilot",
      "section": "projects",
      "supporting_text": "LLM-powered course planner with structured outputs and fallbacks."
     }
    ],
    "main_gaps": [
     "No evaluation tooling built for a team before."
    ],
    "resume_bullets_to_emphasize": [
     "Built PathPilot, an LLM course planner with structured outputs and deterministic fallbacks."
    ],
    "talking_points": [
     {
      "theme": "why_this_role",
      "point": "Evaluation tools are the part of PathPilot I would most like to do properly.",
      "evidence_source_id": "pathpilot",
      "generic": true
     },
     {
      "theme": "relevant_project",
      "point": "PathPilot: structured outputs plus a fallback path for when the reply did not parse.",
      "evidence_source_id": "pathpilot",
      "generic": true
     },
     {
      "theme": "main_strength",
      "point": "Comfortable with Python and FastAPI from start to finish.",
      "evidence_source_id": "pathpilot",
      "generic": true
     },
     {
      "theme": "gap_to_address",
      "point": "I would ask the recruiter whether a 2029 graduate can still apply.",
      "evidence_source_id": "pathpilot",
      "generic": true
     }
    ],
    "outreach_paragraph": null
   },
   "brief_is_edited": false,
   "job": {
    "title": "Machine Learning Intern",
    "location": "Remote",
    "company_id": "examplecorp",
    "url": "https://example.invalid/jobs/demo-6",
    "description_text": "SYNTHETIC DEMO POSTING. ExampleCorp is hiring a Machine Learning Intern to build LLM evaluation tools in Python and FastAPI. Candidates must be graduating in 2028. Pay: $35 per hour. Remote friendly."
   }
  }
 }
};
