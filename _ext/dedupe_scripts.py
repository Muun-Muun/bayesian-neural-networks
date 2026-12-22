"""Jupyter Book adds a few script tags twice; keep the first copy of each."""

def drop_repeats(app, pagename, templatename, context, doctree):
    seen, kept = set(), []
    for js in context.get("script_files", []):
        key = (str(getattr(js, "filename", js)), str(getattr(js, "attributes", {}).get("body")))
        if key not in seen:
            seen.add(key)
            kept.append(js)
    context["script_files"] = kept

def setup(app):
    app.connect("html-page-context", drop_repeats, priority=900)
    return {"parallel_read_safe": True}
