"""
Builds the built-in demo workspace: a fictional B2B SaaS company, "Nimbus Analytics".

Data  (data/demo/*.csv): customers, invoices, support_tickets
Docs  (docs/demo/*.pdf): metrics handbook, pricing & refund policy, Q3 2026 board report

The board report's numbers are computed from the generated data, so questions that
combine documents and data ("why did churn rise in Q3?") have consistent answers.

    python -m jarvis.demo.build_demo
"""
from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "demo"
DOCS = ROOT / "docs" / "demo"
SEED = 7

REGIONS = {"North America": 0.38, "Europe": 0.30, "APAC": 0.22, "LATAM": 0.10}
INDUSTRIES = ["Software", "Retail", "Healthcare", "Finance", "Education", "Manufacturing", "Media"]
PLANS = {"Starter": 0.55, "Growth": 0.33, "Enterprise": 0.12}
SEATS = {"Starter": (2, 10), "Growth": (8, 40), "Enterprise": (40, 250)}
START, END = date(2025, 1, 1), date(2026, 11, 30)
PRICE_CHANGE = pd.Timestamp("2026-07-01")


def price(plan: str, month: pd.Timestamp) -> float:
    if plan == "Starter":
        return 29.0 if month < PRICE_CHANGE else 39.0
    return {"Growth": 79.0, "Enterprise": 140.0}[plan]


def build(n_customers: int = 1400) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(SEED)
    months = pd.date_range(START, END, freq="MS")
    signup_month = rng.choice(len(months), n_customers, p=np.linspace(1.4, 0.6, len(months)) / np.linspace(1.4, 0.6, len(months)).sum())
    cust = pd.DataFrame({
        "customer_id": [f"C{10000 + i}" for i in range(n_customers)],
        "company": [f"{w} {s}" for w, s in zip(
            rng.choice(["Blue", "North", "Bright", "Atlas", "Pine", "Nova", "Quantum", "Silver", "Red", "Cedar", "Lumen", "Apex"], n_customers),
            rng.choice(["Labs", "Systems", "Group", "Works", "Health", "Retail", "Capital", "Studio", "Logistics", "Learning"], n_customers))],
        "industry": rng.choice(INDUSTRIES, n_customers),
        "region": rng.choice(list(REGIONS), n_customers, p=list(REGIONS.values())),
        "plan": rng.choice(list(PLANS), n_customers, p=list(PLANS.values())),
        "signup_date": [months[m] + pd.Timedelta(days=int(rng.integers(0, 27))) for m in signup_month],
    })
    cust["seats"] = [int(rng.integers(*SEATS[p])) for p in cust["plan"]]

    # monthly churn hazard; Starter in APAC reacts strongly to the July 2026 price rise,
    # and APAC support delays add churn across plans in Q3 2026
    churn_date, invoices = [], []
    for c in cust.itertuples():
        active_months = months[months >= c.signup_date.to_period("M").to_timestamp()]
        churned = None
        for m in active_months:
            hz = {"Starter": 0.022, "Growth": 0.012, "Enterprise": 0.005}[c.plan]
            if m >= PRICE_CHANGE and c.plan == "Starter":
                hz *= 2.6 if c.region == "APAC" else 1.5
            if pd.Timestamp("2026-07-01") <= m <= pd.Timestamp("2026-09-30") and c.region == "APAC":
                hz *= 1.6
            invoices.append((c.customer_id, m, c.plan, round(c.seats * price(c.plan, m) * rng.uniform(0.97, 1.0), 2)))
            if rng.random() < hz:
                churned = (m + pd.offsets.MonthEnd(0)).date()
                break
        churn_date.append(churned)
    cust["churn_date"] = pd.to_datetime(churn_date)
    cust["status"] = np.where(cust["churn_date"].notna(), "churned", "active")
    cust["signup_date"] = pd.to_datetime(cust["signup_date"]).dt.date
    cust["churn_date"] = cust["churn_date"].dt.date

    inv = pd.DataFrame(invoices, columns=["customer_id", "invoice_month", "plan", "amount_usd"])
    inv.insert(0, "invoice_id", [f"INV{200000 + i}" for i in range(len(inv))])
    inv["invoice_month"] = inv["invoice_month"].dt.date

    # support tickets; APAC resolution times spike in Q3 2026 (staffing gap)
    rows = []
    cats = ["Billing", "Bug", "How-to", "Integration", "Performance", "Account"]
    for c in cust.itertuples():
        end = pd.Timestamp(c.churn_date) if pd.notna(c.churn_date) else pd.Timestamp(END)
        span = max((end - pd.Timestamp(c.signup_date)).days, 1)
        n = rng.poisson(span / 365 * {"Starter": 3, "Growth": 6, "Enterprise": 14}[c.plan])
        for _ in range(n):
            created = pd.Timestamp(c.signup_date) + pd.Timedelta(days=int(rng.integers(0, span)))
            cat = rng.choice(cats, p=[0.2, 0.22, 0.25, 0.15, 0.1, 0.08])
            if created >= PRICE_CHANGE and c.plan == "Starter" and rng.random() < 0.35:
                cat = "Billing"
            prio = rng.choice(["P1", "P2", "P3"], p=[0.08, 0.32, 0.6])
            base = {"P1": 5, "P2": 20, "P3": 50}[prio]
            slow = 2.3 if (c.region == "APAC" and pd.Timestamp("2026-07-01") <= created <= pd.Timestamp("2026-09-30")) else 1.0
            hours = round(base * slow * rng.lognormal(0, 0.45), 1)
            csat = int(np.clip(round(5 - hours / (base * 1.8) - rng.normal(0, 0.6)), 1, 5))
            rows.append((c.customer_id, created.date(), cat, prio, hours, csat))
    tix = pd.DataFrame(rows, columns=["customer_id", "created_date", "category", "priority", "resolution_hours", "csat"])
    tix = tix.sort_values("created_date").reset_index(drop=True)
    tix.insert(0, "ticket_id", [f"T{500000 + i}" for i in range(len(tix))])
    return {"customers": cust, "invoices": inv, "support_tickets": tix}


def quarter_metrics(t: dict[str, pd.DataFrame]) -> dict:
    """Numbers quoted in the board report, computed with the handbook's definitions."""
    c = t["customers"].copy()
    c["signup_date"] = pd.to_datetime(c["signup_date"])
    c["churn_date"] = pd.to_datetime(c["churn_date"])

    def churn_rate(q_start, q_end, mask=None):
        base = c if mask is None else c[mask]
        active_start = base[(base["signup_date"] < q_start) & (base["churn_date"].isna() | (base["churn_date"] >= q_start))]
        churned = active_start[(active_start["churn_date"] >= q_start) & (active_start["churn_date"] <= q_end)]
        return len(churned) / max(len(active_start), 1), len(churned), len(active_start)

    q2 = (pd.Timestamp("2026-04-01"), pd.Timestamp("2026-06-30"))
    q3 = (pd.Timestamp("2026-07-01"), pd.Timestamp("2026-09-30"))
    inv = t["invoices"].copy()
    inv["invoice_month"] = pd.to_datetime(inv["invoice_month"])
    mrr = inv.groupby("invoice_month")["amount_usd"].sum()
    tix = t["support_tickets"].copy()
    tix["created_date"] = pd.to_datetime(tix["created_date"])
    apac = c.set_index("customer_id")["region"]
    tix["region"] = tix["customer_id"].map(apac)

    def res(q, region):
        s = tix[(tix["created_date"] >= q[0]) & (tix["created_date"] <= q[1]) & (tix["region"] == region)]
        return s["resolution_hours"].median(), s["csat"].mean()

    return {
        "q2_churn": churn_rate(*q2), "q3_churn": churn_rate(*q3),
        "q3_starter_apac": churn_rate(*q3, (c["plan"] == "Starter") & (c["region"] == "APAC")),
        "q2_starter_apac": churn_rate(*q2, (c["plan"] == "Starter") & (c["region"] == "APAC")),
        "q3_growth_ent": churn_rate(*q3, c["plan"] != "Starter"),
        "mrr_jun": mrr.get(pd.Timestamp("2026-06-01"), 0), "mrr_sep": mrr.get(pd.Timestamp("2026-09-01"), 0),
        "apac_res_q2": res(q2, "APAC"), "apac_res_q3": res(q3, "APAC"), "eu_res_q3": res(q3, "Europe"),
    }


def write_pdfs(m: dict) -> None:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table

    ss = getSampleStyleSheet()
    DOCS.mkdir(parents=True, exist_ok=True)

    def make(name, title, pages):
        doc = SimpleDocTemplate(str(DOCS / name), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                                title=title, author="Nimbus Analytics (fictional)")
        flow = [Paragraph(title, ss["Title"])]
        for i, page in enumerate(pages):
            if i:
                flow.append(PageBreak())
            for kind, content in page:
                if kind == "h":
                    flow += [Paragraph(content, ss["Heading2"]), Spacer(1, 4)]
                elif kind == "p":
                    flow += [Paragraph(content, ss["BodyText"]), Spacer(1, 6)]
                elif kind == "t":
                    flow += [Table(content, hAlign="LEFT", style=[("GRID", (0, 0), (-1, -1), 0.4, "#999999"),
                                                                  ("BACKGROUND", (0, 0), (-1, 0), "#e8eef7")]), Spacer(1, 8)]
        doc.build(flow)

    make("Nimbus_Metrics_Handbook.pdf", "Nimbus Analytics - Metrics Handbook", [
        [("p", "This handbook defines the official business metrics used in Nimbus reporting. All dashboards and board "
               "packs must use these definitions. Nimbus Analytics is a fictional company used for demonstration."),
         ("h", "Monthly Recurring Revenue (MRR)"),
         ("p", "MRR is the sum of invoiced subscription amounts for a calendar month (invoices.amount_usd grouped by "
               "invoice_month). One-off services and refunds are excluded. ARR is MRR multiplied by 12."),
         ("h", "Customer (logo) churn rate"),
         ("p", "A customer is churned when their status is 'churned'; the churn_date is the last day of their final paid "
               "month. Quarterly churn rate = customers whose churn_date falls in the quarter divided by customers active "
               "at the start of the quarter (signed up before the quarter and not yet churned). Churn is always reported "
               "as logo churn unless revenue churn is stated explicitly.")],
        [("h", "Support metrics and service levels"),
         ("p", "Resolution time is measured in hours from ticket creation to resolution. We report the median, not the "
               "mean, because a few very long tickets distort the average. CSAT is a 1-5 rating collected after "
               "resolution; the target is an average of 4.0 or higher."),
         ("t", [["Priority", "Meaning", "Resolution target"], ["P1", "Service down / data loss", "8 hours"],
                ["P2", "Major feature impaired", "24 hours"], ["P3", "Question or minor issue", "72 hours"]]),
         ("h", "Regions"),
         ("p", "Customers are assigned to one of four regions: North America, Europe, APAC (Asia-Pacific) and LATAM. "
               "The APAC support team is based in Singapore and covers all APAC time zones.")],
    ])

    make("Nimbus_Pricing_and_Refund_Policy_2026.pdf", "Nimbus Analytics - Pricing and Refund Policy 2026", [
        [("h", "Plans and list prices (per seat, per month)"),
         ("t", [["Plan", "Price until 30 June 2026", "Price from 1 July 2026", "Seat range"],
                ["Starter", "$29", "$39", "2-10 seats"], ["Growth", "$79", "$79", "8-40 seats"],
                ["Enterprise", "$140 (typical)", "$140 (typical)", "40+ seats, custom contract"]]),
         ("p", "The Starter price rose from $29 to $39 per seat on 1 July 2026 (a 34% increase) to fund the new "
               "automation features. Existing Starter customers received 30 days' notice by email. Growth and "
               "Enterprise prices did not change in 2026."),
         ("h", "Annual billing"),
         ("p", "Customers paying annually in advance receive a 15% discount on the list price.")],
        [("h", "Refund policy"),
         ("p", "New customers may cancel within 14 days of their first invoice for a full refund. After 14 days, "
               "subscriptions are non-refundable, but customers can cancel at any time and keep access until the end "
               "of the paid month. Refunds for service outages follow the SLA credit schedule: 10% credit for each P1 "
               "incident that misses the 8-hour resolution target, capped at 50% of that month's invoice."),
         ("h", "Discount authority"),
         ("p", "Account managers may offer up to 20% retention discount for 3 months without approval. Larger "
               "discounts require approval from the VP of Customer Success.")],
    ])

    q2c, q3c = m["q2_churn"], m["q3_churn"]
    q3sa, q2sa = m["q3_starter_apac"], m["q2_starter_apac"]
    make("Nimbus_Q3_2026_Board_Report.pdf", "Nimbus Analytics - Q3 2026 Board Report", [
        [("h", "Summary"),
         ("p", f"MRR moved from ${m['mrr_jun']:,.0f} in June to ${m['mrr_sep']:,.0f} in September 2026. The Starter "
               f"price rise lifted revenue per Starter seat, but customer churn rose from {q2c[0]:.1%} in Q2 to "
               f"{q3c[0]:.1%} in Q3 ({q3c[1]} customers lost out of {q3c[2]} active at the start of the quarter)."),
         ("h", "What drove the churn increase"),
         ("p", f"Two causes. First, the 1 July Starter price increase: Starter customers in APAC churned at "
               f"{q3sa[0]:.1%} in Q3, up from {q2sa[0]:.1%} in Q2, and billing became the most common support ticket "
               f"category for Starter accounts. Growth and Enterprise churn stayed low at {m['q3_growth_ent'][0]:.1%}. "
               f"Second, an APAC support staffing gap after two Singapore engineers left in June: median APAC "
               f"resolution time rose from {m['apac_res_q2'][0]:.1f} hours in Q2 to {m['apac_res_q3'][0]:.1f} hours in "
               f"Q3, and APAC CSAT fell to {m['apac_res_q3'][1]:.2f} (Europe: {m['eu_res_q3'][1]:.2f}).")],
        [("h", "Actions approved"),
         ("p", "1) Retention offer for at-risk Starter accounts: 20% discount for 3 months (within account-manager "
               "authority). 2) Hire three APAC support engineers by November 2026; interim cover from the Europe team "
               "for P1 tickets. 3) Introduce an annual Starter plan at the old effective price ($29 per seat with "
               "annual prepayment) to reduce price-driven churn. 4) Weekly churn and support SLA review until Q4 close."),
         ("h", "Q4 2026 targets"),
         ("p", "Bring quarterly logo churn back below 6%, median APAC resolution time below 30 hours, and APAC CSAT "
               "back above 4.0.")],
    ])


def write_more_pdfs(m: dict) -> None:
    """Customer Success playbook, security policy and the Q2 board report."""
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table

    ss = getSampleStyleSheet()

    def make(name, title, pages):
        doc = SimpleDocTemplate(str(DOCS / name), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, title=title)
        flow = [Paragraph(title, ss["Title"])]
        for i, page in enumerate(pages):
            if i:
                flow.append(PageBreak())
            for kind, content in page:
                flow += ([Paragraph(content, ss["Heading2"])] if kind == "h" else
                         [Table(content, hAlign="LEFT", style=[("GRID", (0, 0), (-1, -1), 0.4, "#999999")])] if kind == "t"
                         else [Paragraph(content, ss["BodyText"])]) + [Spacer(1, 6)]
        doc.build(flow)

    make("Nimbus_Customer_Success_Playbook.pdf", "Nimbus Analytics - Customer Success Playbook", [
        [("h", "Customer health score"),
         ("p", "Every account gets a health score from 0 to 100, recalculated weekly. It combines product usage (40%), "
               "support experience (25%), billing status (20%) and executive engagement (15%). Usage is the share of "
               "paid seats active in the last 14 days. Support experience falls when tickets breach their resolution "
               "target or CSAT is below 3."),
         ("h", "At-risk criteria"),
         ("p", "An account is flagged at risk when any of the following is true: health score below 50; fewer than "
               "40% of seats active for two consecutive weeks; two or more Billing tickets in 30 days; a P1 ticket that "
               "missed its 8-hour target; or a downgrade request. At-risk accounts must be contacted within 2 business "
               "days by their Customer Success Manager (CSM).")],
        [("h", "Escalation matrix"),
         ("t", [["Situation", "Owner", "Escalate to", "Within"],
                ["At-risk Starter account", "Pooled CSM team", "CS Team Lead", "5 business days"],
                ["At-risk Growth account", "Named CSM", "CS Team Lead", "3 business days"],
                ["At-risk Enterprise account", "Named CSM", "VP Customer Success", "1 business day"],
                ["Cancellation request", "CSM", "Retention desk", "Same day"]]),
         ("p", "Starter accounts are served by a pooled CSM team with digital-first outreach. Growth and Enterprise "
               "accounts have a named CSM. Enterprise accounts also get a quarterly business review (QBR).")],
        [("h", "Renewals and retention offers"),
         ("p", "Renewal conversations start 90 days before contract end for Enterprise and 30 days for Growth. "
               "Starter plans renew monthly. Retention offers follow the discount authority in the Pricing Policy: up "
               "to 20% for 3 months without approval. Offers must be logged in the CRM with the reason for the risk."),
         ("h", "Onboarding"),
         ("p", "New accounts complete onboarding within 30 days: kick-off call, data connection, first dashboard and "
               "a training session. Accounts that miss onboarding milestones churn at roughly twice the normal rate, so "
               "onboarding completion is reviewed weekly.")],
    ])

    make("Nimbus_Security_and_Data_Policy.pdf", "Nimbus Analytics - Security and Data Policy", [
        [("h", "Data residency"),
         ("p", "Customer data is stored in the region chosen at signup: US (Virginia), EU (Frankfurt) or APAC "
               "(Singapore). Data never leaves the selected region except for encrypted backups, which stay within the "
               "same jurisdiction."),
         ("h", "Retention and deletion"),
         ("p", "After cancellation, customer data is kept for 90 days so the account can be restored, then "
               "permanently deleted within a further 30 days. Customers can request immediate deletion at any time; "
               "deletion requests are completed within 7 days and confirmed in writing.")],
        [("h", "Certifications and access control"),
         ("p", "Nimbus holds SOC 2 Type II and ISO 27001 certifications, renewed annually. All staff access to "
               "production data requires single sign-on with hardware-key multi-factor authentication, and access is "
               "reviewed every quarter. Support engineers can view customer data only with the customer's consent, "
               "granted per ticket."),
         ("h", "Backups and recovery"),
         ("p", "Databases are backed up every hour. The recovery point objective (RPO) is 1 hour and the recovery "
               "time objective (RTO) is 4 hours. Restore drills are run twice a year."),
         ("h", "Incident notification"),
         ("p", "Customers are notified of any confirmed security incident affecting their data within 72 hours, in "
               "line with GDPR. Service incidents are posted on the public status page within 15 minutes.")],
    ])

    q2c = m["q2_churn"]
    make("Nimbus_Q2_2026_Board_Report.pdf", "Nimbus Analytics - Q2 2026 Board Report", [
        [("h", "Summary"),
         ("p", f"Q2 2026 was a stable quarter. Customer churn was {q2c[0]:.1%} ({q2c[1]} customers out of {q2c[2]} "
               f"active at the start of the quarter), within the target of 6%. MRR reached ${m['mrr_jun']:,.0f} in June. "
               f"Median APAC resolution time was {m['apac_res_q2'][0]:.1f} hours, within target."),
         ("h", "Decisions taken"),
         ("p", "The board approved a Starter price increase from $29 to $39 per seat from 1 July 2026 to fund the "
               "automation roadmap. Finance modelled up to 2 percentage points of additional Starter churn as "
               "acceptable. Management flagged that two APAC support engineers had resigned in June and that "
               "replacements were being recruited.")],
        [("h", "Risks for Q3"),
         ("p", "1) Price sensitivity among small Starter customers, especially in APAC where competitors price lower. "
               "2) Reduced APAC support capacity until new hires start. 3) Currency movements affecting APAC "
               "invoices billed in USD.")],
    ])


def main() -> None:
    tables = build()
    DATA.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(DATA / f"{name}.csv", index=False)
        print(f"{name:16s} {len(df):>7,} rows")
    m = quarter_metrics(tables)
    write_pdfs(m)
    write_more_pdfs(m)
    print({k: (round(v[0], 4) if isinstance(v, tuple) else round(v, 1)) for k, v in m.items()})


if __name__ == "__main__":
    main()
