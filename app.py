import os

import google.generativeai as genai
import streamlit as st


MODEL_NAME = "gemini-2.5-flash"
PAGE_TITLE = "Gemini Chatbot"


def load_api_key() -> str:
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Set GEMINI_API_KEY or GOOGLE_API_KEY in your Streamlit Cloud app secrets."
        )
    return api_key


def configure_page() -> None:
    st.set_page_config(page_title=PAGE_TITLE, page_icon=":speech_balloon:", layout="centered")
    st.title("Gemini Chatbot")
    st.caption(f"Model: `{MODEL_NAME}`")


def init_session() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []


def render_history() -> None:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])


def build_chat_session():
    history = []
    for message in st.session_state.messages:
        role = "model" if message["role"] == "assistant" else "user"
        history.append({"role": role, "parts": [message["content"]]})

    model = genai.GenerativeModel(MODEL_NAME)
    return model.start_chat(history=history)


def main() -> None:
    configure_page()
    init_session()

    try:
        genai.configure(api_key=load_api_key())
    except RuntimeError as error:
        st.error(str(error))
        st.info(
            "In Streamlit Community Cloud, add `GEMINI_API_KEY` to your app secrets "
            "or environment variables."
        )
        st.stop()

    with st.sidebar:
        st.subheader("Settings")
        if st.button("Clear chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

        st.markdown(
            """
            **Environment variable**

            - `GEMINI_API_KEY`
            - or `GOOGLE_API_KEY`
            """
        )

    render_history()

    prompt = st.chat_input("Type your message")
    if not prompt:
        return

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    chat = build_chat_session()

    with st.chat_message("assistant"):
        response_area = st.empty()
        streamed_text = ""

        try:
            response = chat.send_message(prompt, stream=True)
            for chunk in response:
                chunk_text = getattr(chunk, "text", "")
                if not chunk_text:
                    continue
                streamed_text += chunk_text
                response_area.markdown(streamed_text)
        except Exception as error:  # noqa: BLE001
            streamed_text = f"An error occurred while generating a response: `{error}`"
            response_area.error(streamed_text)

    st.session_state.messages.append(
        {"role": "assistant", "content": streamed_text}
    )


if __name__ == "__main__":
    main()
