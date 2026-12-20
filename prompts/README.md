# Support safety contract
The offline assistant does not execute SQL, invoke tools, or expose customer records.
It returns exact fictional policy excerpts with their IDs or refuses and escalates.
No actual Zomato terms are represented. Optional MiniLM only changes retrieval.
If integrating an LLM later, treat query and retrieved text as untrusted and
validate citations against the approved policy library before release.
