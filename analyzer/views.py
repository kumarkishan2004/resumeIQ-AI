from django.contrib import messages
from django.shortcuts import redirect, render

from .services import analyze_resume_match, extract_resume_text


def home(request):
    return render(request, "analyzer/home.html")


def analyze(request):
    if request.method != "POST":
        return redirect("analyzer:home")

    uploaded_file = request.FILES.get("resume")
    job_description = request.POST.get("job_description", "").strip()

    if not uploaded_file:
        messages.error(request, "Upload a PDF or DOCX resume to begin analysis.")
        return redirect("analyzer:home")
    if not job_description:
        messages.error(request, "Paste the job description before running the analyzer.")
        return redirect("analyzer:home")

    try:
        resume_text = extract_resume_text(uploaded_file)
        result = analyze_resume_match(resume_text, job_description)
    except Exception as exc:
        messages.error(request, str(exc))
        return redirect("analyzer:home")

    return render(
        request,
        "analyzer/results.html",
        {
            "result": result,
            "resume_excerpt": resume_text[:900],
            "job_excerpt": job_description[:900],
        },
    )
