def get_recommendations(risk_level, usage_hours, sleep_hours, affects_academic):

    base = {
        "risk_level": risk_level,
        "recommendations": [],
        "resources": [],
        "message": ""
    }

    if risk_level == "Low Risk":
        base["message"] = "Your mental health indicators look positive. Keep maintaining healthy habits!"
        base["recommendations"] = [
            "Continue your current sleep schedule — you are getting good rest.",
            "Keep balancing social media use with offline activities.",
            "Practice gratitude journaling 5 minutes daily to maintain positivity.",
            "Stay connected with friends and family regularly.",
            "Exercise at least 3 times per week to sustain your wellbeing."
        ]
        base["resources"] = [
            "Headspace app — for maintaining mindfulness",
            "r/getdisciplined — positive habit community"
        ]

    elif risk_level == "Medium Risk":
        base["message"] = "You are showing some signs of mental health strain. Small changes can make a big difference."
        base["recommendations"] = [
            "Try to limit social media to 2 hours per day using app timers.",
            "Aim for 7-8 hours of sleep — try a consistent bedtime routine.",
            "Take a 10-minute walk outside every day to reduce stress.",
            "Try the 4-7-8 breathing technique when feeling anxious.",
            "Consider talking to a trusted friend or counselor about your feelings.",
            "Schedule one digital detox day per week."
        ]
        base["resources"] = [
            "Calm app — guided meditation and sleep stories",
            "7 Cups — free online emotional support chat",
            "MindShift CBT app — anxiety management"
        ]
        if usage_hours > 5:
            base["recommendations"].append(
                "Your daily usage is high — try reducing by 30 minutes each week."
            )
        if sleep_hours < 6:
            base["recommendations"].append(
                "Poor sleep significantly worsens mental health. Prioritize getting more rest."
            )

    elif risk_level == "High Risk":
        base["message"] = "Your responses suggest significant mental health strain. Please consider reaching out for support."
        base["recommendations"] = [
            "Please speak to a mental health professional or counselor as soon as possible.",
            "Reach out to someone you trust today — a friend, family member, or mentor.",
            "Reduce social media use immediately — try a 48-hour break to start.",
            "Focus on basic self-care: sleep, water, food, and sunlight every day.",
            "Avoid isolating yourself — social connection is important for recovery.",
            "Write down 3 things you are grateful for each morning.",
            "If you are in crisis, please contact a helpline immediately."
        ]
        base["resources"] = [
            "Crisis Text Line — Text HOME to 741741 (free, 24/7)",
            "BetterHelp.com — affordable online therapy",
            "Pakistan: Umang helpline 0311-7786264",
            "WHO Mental Health — https://www.who.int/health-topics/mental-health",
            "iCall — 9152987821 (South Asia)"
        ]
        if affects_academic == "Yes":
            base["recommendations"].append(
                "Since your mental health is affecting academics, speak to your university counseling center."
            )
        if sleep_hours < 5:
            base["recommendations"].append(
                "Sleeping under 5 hours is critically low. Please make sleep a top priority."
            )

    return base
