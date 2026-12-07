"""Generate the two sample PDFs in samples/ for a FICTIONAL company, so the demo has documents with known answers.

Run: .venv/bin/python scripts/make_samples.py
"""
from pathlib import Path

from fpdf import FPDF

OUT = Path(__file__).resolve().parent.parent / "samples"

HANDBOOK = ("Northwind Cloud - Employee Handbook (fictional company, demo document)", [
    ("1. Welcome and working hours",
     "Northwind Cloud is a fictional company used to demonstrate document question answering. Core working hours "
     "are 10:00 to 16:00 in your local time zone; outside core hours, schedules are flexible. Every employee has "
     "a weekly one-to-one meeting with their manager. New employees complete security training within their "
     "first 14 days."),
    ("2. Leave policy",
     "Full-time employees receive 24 days of paid annual leave per calendar year. Up to 5 unused days can be "
     "carried over into the next year; any further unused days expire on 31 March. Sick leave is 10 days per "
     "year and does not require a medical certificate for absences of up to 2 consecutive days. Primary "
     "caregivers receive 26 weeks of paid parental leave, and secondary caregivers receive 6 weeks."),
    ("3. Expenses",
     "Travel meals are reimbursed up to 40 US dollars per day. Submit receipts within 30 days of the expense. "
     "Any single expense above 500 US dollars needs written approval from your manager before you pay. Economy "
     "class is the default for flights shorter than 6 hours; business class needs director approval. Personal "
     "items, fines and alcohol are not reimbursed."),
    ("4. Remote work and security",
     "Employees may work remotely from any country where Northwind Cloud has a registered entity, for up to 60 "
     "days per year outside their home country. Company laptops must use full-disk encryption, and all accounts "
     "must use multi-factor authentication. Report a lost device or a suspected security incident to the "
     "security team within 1 hour. Customer data must never be copied to personal devices."),
])

PRODUCT = ("Northwind Cloud - Plans, SLA and Support (fictional company, demo document)", [
    ("1. Plans",
     "The Starter plan costs 29 US dollars per month and includes 3 users and 50 GB of storage. The Team plan "
     "costs 99 US dollars per month and includes 20 users and 1 TB of storage. Enterprise pricing is custom and "
     "includes single sign-on, audit logs and a dedicated account manager. Annual billing gives a 15 percent "
     "discount on Starter and Team."),
    ("2. Service level agreement",
     "The Team plan has a monthly uptime commitment of 99.9 percent, and the Enterprise plan has 99.95 percent. "
     "The Starter plan has no uptime commitment. If monthly uptime falls below the commitment, the customer "
     "receives a service credit of 10 percent of that month's fee; below 99.0 percent the credit is 25 percent. "
     "Credits must be requested within 30 days and are the customer's only remedy for downtime."),
    ("3. Support, data retention and regions",
     "Enterprise customers get a 1-hour first response for priority-1 incidents, around the clock. Team "
     "customers get a 4-hour first response during business hours, and Starter customers get email support "
     "with a 2-business-day response. Backups are kept for 30 days. Data deleted by a customer is permanently "
     "purged after 14 days. Data is hosted in three regions: US East (Virginia), EU West (Ireland) and Asia "
     "Pacific (Mumbai), and customers choose one region at sign-up."),
])


def write(path: Path, title: str, sections: list[tuple[str, str]]) -> None:
    pdf = FPDF(format="A4")
    pdf.set_margins(20, 20, 20)
    for heading, body in sections:
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 9)
        pdf.cell(0, 6, title, new_x="LMARGIN", new_y="NEXT")
        pdf.ln(4)
        pdf.set_font("Helvetica", "B", 15)
        pdf.cell(0, 9, heading, new_x="LMARGIN", new_y="NEXT")
        pdf.ln(2)
        pdf.set_font("Helvetica", "", 11)
        pdf.multi_cell(0, 6, body)
    pdf.output(str(path))


def main() -> None:
    OUT.mkdir(exist_ok=True)
    write(OUT / "northwind_employee_handbook.pdf", *HANDBOOK)
    write(OUT / "northwind_plans_sla_support.pdf", *PRODUCT)
    print("wrote", ", ".join(p.name for p in sorted(OUT.glob("*.pdf"))))


if __name__ == "__main__":
    main()
