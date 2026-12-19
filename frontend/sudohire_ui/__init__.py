"""sudohire Streamlit frontend helpers.

Everything in this package except ``views`` and ``session`` is plain Python
with no Streamlit import, so it can be unit tested without a running app.
The frontend talks to the API over HTTP only; it never imports from src/.
"""
