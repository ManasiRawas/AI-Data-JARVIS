"""Golden test set for the Nimbus demo workspace."""

# Text-to-SQL: graded by execution accuracy - the generated query's result must match the
# reference query's result (values compared, column names and row order ignored).
SQL_CASES = [
    ("How many customers are there in total?", "SELECT COUNT(*) FROM customers"),
    ("How many customers have churned?", "SELECT COUNT(*) FROM customers WHERE status = 'churned'"),
    ("How many active customers are on each plan?",
     "SELECT plan, COUNT(*) FROM customers WHERE status = 'active' GROUP BY plan"),
    ("Which region has the most customers?",
     "SELECT region FROM customers GROUP BY region ORDER BY COUNT(*) DESC LIMIT 1"),
    ("What was total invoiced revenue in 2025?",
     "SELECT ROUND(SUM(amount_usd), 2) FROM invoices WHERE year(invoice_month) = 2025"),
    ("What was MRR in September 2026?",
     "SELECT ROUND(SUM(amount_usd), 2) FROM invoices WHERE invoice_month = DATE '2026-09-01'"),
    ("How many customers churned in each quarter of 2026?",
     "SELECT quarter(churn_date) AS q, COUNT(*) FROM customers WHERE year(churn_date) = 2026 GROUP BY q"),
    ("What is the average number of seats per plan?",
     "SELECT plan, ROUND(AVG(seats), 2) FROM customers GROUP BY plan"),
    ("Which ticket category is the most common?",
     "SELECT category FROM support_tickets GROUP BY category ORDER BY COUNT(*) DESC LIMIT 1"),
    ("What is the median resolution time in hours for P1 tickets?",
     "SELECT ROUND(MEDIAN(resolution_hours), 2) FROM support_tickets WHERE priority = 'P1'"),
    ("What is the average CSAT by region?",
     "SELECT c.region, ROUND(AVG(t.csat), 2) FROM support_tickets t JOIN customers c USING (customer_id) GROUP BY c.region"),
    ("How many Starter customers in APAC churned between July and September 2026?",
     "SELECT COUNT(*) FROM customers WHERE plan = 'Starter' AND region = 'APAC' "
     "AND churn_date BETWEEN DATE '2026-07-01' AND DATE '2026-09-30'"),
    ("Which industry generated the most invoiced revenue?",
     "SELECT c.industry FROM invoices i JOIN customers c USING (customer_id) GROUP BY c.industry "
     "ORDER BY SUM(i.amount_usd) DESC LIMIT 1"),
    ("How many support tickets were created in 2026?",
     "SELECT COUNT(*) FROM support_tickets WHERE year(created_date) = 2026"),
    ("What share of tickets are Billing tickets? Give a percentage.",
     "SELECT ROUND(100.0 * COUNT(*) FILTER (WHERE category = 'Billing') / COUNT(*), 2) FROM support_tickets"),
]

# RAG: expected source document and page, facts the answer must contain, or None if the
# documents do not contain the answer (the assistant must decline instead of guessing).
RAG_CASES = [
    ("What is the resolution target for P1 tickets?", "Nimbus_Metrics_Handbook.pdf", 2, ["8 hours"]),
    ("How is quarterly churn rate calculated?", "Nimbus_Metrics_Handbook.pdf", 1, ["start of the quarter"]),
    ("Why do we report median resolution time instead of the mean?", "Nimbus_Metrics_Handbook.pdf", 2, ["median"]),
    ("What did the Starter plan cost before 1 July 2026?", "Nimbus_Pricing_and_Refund_Policy_2026.pdf", 1, ["$29"]),
    ("What is the Starter price from July 2026?", "Nimbus_Pricing_and_Refund_Policy_2026.pdf", 1, ["$39"]),
    ("Can a customer get a refund after 14 days?", "Nimbus_Pricing_and_Refund_Policy_2026.pdf", 2, ["14 days"]),
    ("How much retention discount can an account manager give without approval?",
     "Nimbus_Pricing_and_Refund_Policy_2026.pdf", 2, ["20%"]),
    ("What discount do annual plans get?", "Nimbus_Pricing_and_Refund_Policy_2026.pdf", 1, ["15%"]),
    ("When is an account flagged as at risk?", "Nimbus_Customer_Success_Playbook.pdf", 1, ["50"]),
    ("Who must an at-risk Enterprise account be escalated to?", "Nimbus_Customer_Success_Playbook.pdf", 2,
     ["VP Customer Success"]),
    ("How long is customer data kept after cancellation?", "Nimbus_Security_and_Data_Policy.pdf", 1, ["90 days"]),
    ("What are the RPO and RTO?", "Nimbus_Security_and_Data_Policy.pdf", 2, ["1 hour", "4 hours"]),
    ("Which security certifications does Nimbus hold?", "Nimbus_Security_and_Data_Policy.pdf", 2, ["SOC 2"]),
    ("What caused the churn increase in Q3 2026 according to the board report?", "Nimbus_Q3_2026_Board_Report.pdf", 1,
     ["price"]),
    ("What actions did the board approve after Q3?", "Nimbus_Q3_2026_Board_Report.pdf", 2, ["APAC"]),
    ("How much extra Starter churn did finance consider acceptable for the price rise?",
     "Nimbus_Q2_2026_Board_Report.pdf", 1, ["2 percentage points"]),
    # not in the documents -> must decline
    ("What is Nimbus's parental leave policy?", None, None, []),
    ("Who is the CEO of Nimbus?", None, None, []),
    ("What was the price of the Growth plan in 2024?", None, None, []),
]

ROUTE_CASES = [
    ("How many customers churned in Q3 2026?", "data"),
    ("Show monthly revenue for 2026", "data"),
    ("Top 5 industries by revenue", "data"),
    ("What is our refund policy?", "docs"),
    ("How is churn defined?", "docs"),
    ("Who handles escalations for Enterprise accounts?", "docs"),
    ("Why did churn rise in Q3 and does the data back it up?", "both"),
    ("Is APAC support meeting the resolution targets in the handbook?", "both"),
    ("Hi, what can you do?", "general"),
]

# Follow-ups: (previous question, previous answer, follow-up, words the rewritten question must contain)
FOLLOW_UP_CASES = [
    ("How many customers churned in Q3 2026?", "84 customers churned.", "What about Q2?", ["churn", "q2"]),
    ("What was MRR in September 2026?", "MRR was $4.0M.", "And in August?", ["mrr", "august"]),
    ("What is the average CSAT by region?", "APAC is lowest.", "Now split it by category", ["csat", "categor"]),
    ("What is the refund policy?", "Refunds within 14 days.", "Does that apply to annual plans?", ["refund", "annual"]),
    ("How many active customers are on each plan?", "Starter has the most.", "Only for Europe", ["plan", "europe"]),
    ("What is the resolution target for P1 tickets?", "8 hours.", "Are we meeting it in APAC?", ["p1", "apac"]),
]
