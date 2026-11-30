"""Create a small educational labeled email dataset.
Replace this synthetic dataset with a real labeled corpus for meaningful evaluation.
"""
import random
import pandas as pd

random.seed(42)

phishing_subjects = [
    "Urgent account verification required", "Your account has been suspended",
    "Security alert: confirm your details", "Payment failed - action needed",
    "Mailbox storage almost full", "Unusual login detected"
]
phishing_bodies = [
    "Dear customer, your account will be locked today. Click {url} to verify your password immediately.",
    "We detected unusual activity. Confirm your account now at {url} or access will be suspended.",
    "Your payment is on hold. Update your billing information using {url} within 24 hours.",
    "Your mailbox is full. Click here {url} to restore access and enter your login credentials.",
    "You have won a reward. Claim it now at {url}. Act fast to avoid losing this offer.",
    "Please review the attached security notice and verify your identity at {url}."
]
safe_subjects = [
    "Meeting notes for tomorrow", "Project update", "Your weekly statement",
    "Schedule confirmation", "Course materials are available", "Team lunch plans"
]
safe_bodies = [
    "Hello, I have attached the notes from our meeting. Please review them when you have time.",
    "The project is progressing well. We will discuss the next steps during our scheduled meeting.",
    "Your monthly statement is available in the usual customer portal. Contact support if you have questions.",
    "This is a reminder about our appointment tomorrow at 10 AM. Let me know if the time needs to change.",
    "The course materials are available on the college learning platform. Please read chapter two before class.",
    "Thanks for your help with the report. I will share the updated document this afternoon."
]

urls = [
    "http://192.168.1.45/verify", "http://bit.ly/account-check",
    "http://secure-login.example.xyz/update", "https://account-check.example.com/confirm"
]

rows = []
for _ in range(250):
    rows.append({
        "subject": random.choice(phishing_subjects),
        "body": random.choice(phishing_bodies).format(url=random.choice(urls)),
        "label": "phishing"
    })
for _ in range(250):
    rows.append({
        "subject": random.choice(safe_subjects),
        "body": random.choice(safe_bodies),
        "label": "safe"
    })

random.shuffle(rows)
pd.DataFrame(rows).to_csv("emails_dataset.csv", index=False)
print("Created emails_dataset.csv with 500 synthetic labeled emails.")
