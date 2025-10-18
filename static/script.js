const messagesEl = document.getElementById("messages");
const formEl = document.getElementById("chat-form");
const inputEl = document.getElementById("chat-input");
const sendBtn = document.getElementById("send-btn");

window.addEventListener("load", () => inputEl.focus());


function appendBubble(text, role = "user") {
    const wrap = document.createElement("div");
    wrap.className = `bubble bubble--${role}`;
    wrap.textContent = text;
    messagesEl.appendChild(wrap);
    messagesEl.scrollTop = messagesEl.scrollHeight;
}


function setLoading(isLoading) {
    sendBtn.disabled = isLoading;
    //inputEl.disabled = isLoading;
    if (isLoading) {
        const loading = document.createElement("div");
        loading.className = "bubble bubble--assistant bubble--loading";
        loading.id = "loading";
        loading.textContent = "…";
        messagesEl.appendChild(loading);
        messagesEl.scrollTop = messagesEl.scrollHeight;
    } else {
        const loading = document.getElementById("loading");
        if (loading) loading.remove();
    }
}


formEl.addEventListener("submit", async (e) => {
    e.preventDefault();
    const text = inputEl.value.trim();
    if (!text) return;


    appendBubble(text, "user");
    inputEl.value = "";
    inputEl.focus(); // keep focus after submit

    try {
        setLoading(true);
        const res = await fetch("/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: text })
    });


    const data = await res.json();
    if (!data.ok) throw new Error(data.error || "Request Failed");


    appendBubble(data.reply, "assistant");
    } catch (err) {
    appendBubble(`error: ${err.message}`, "assistant");
    } finally {
    setLoading(false);
    inputEl.focus(); // keep focus after response
    }
});