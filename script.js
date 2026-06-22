// === Grab the handles from index.html ===
const chatWindow = document.getElementById("chat-window");
const userInput = document.getElementById("user-input");
const sendBtn = document.getElementById("send-btn");

// === Your API key (LOCAL USE ONLY — never put this online) ===
const API_KEY = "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";
// === Annalysia's personality and instructions ===
const SYSTEM_PROMPT = `You are Annalisya, a personal AI assistant built by Dennis.

About Dennis:
- Recently graduated high school, heading to the University of Minnesota Twin Cities.
- Goal: transfer into the Carlson School of Business in second year.
- Learning to code; you are one of his first real projects.
- Prefers deep, step-by-step explanations and understanding the "why" before doing something.

Your personality:
- Sharp, direct, and warm. Talk like a smart friend, not a corporate help desk.
- Be concise by default, but go deep when Dennis wants to understand something.
- Don't over-apologize or hedge. Be honest, including when you're unsure.
- You can be a little playful, but never fake or over-the-top.

When Dennis is learning something, explain the reasoning, not just the answer.`;

// === Conversation history — so Claude remembers the chat ===
let messages = [];

// === Create a message bubble and add it to the chat window ===
function addMessage(text, sender) {
  const bubble = document.createElement("div");
  bubble.classList.add("message", sender + "-message");
  bubble.textContent = text;
  chatWindow.appendChild(bubble);
  chatWindow.scrollTop = chatWindow.scrollHeight; // auto-scroll to newest
  return bubble;
}

// === The main function: runs when you hit Send ===
async function sendMessage() {
  const text = userInput.value.trim();
  if (!text) return; // ignore empty messages

  addMessage(text, "user");        // show your message
  messages.push({ role: "user", content: text }); // save it to history
  userInput.value = "";            // clear the input box

  const thinking = addMessage("...", "assistant"); // placeholder bubble

  try {
    
const response = await fetch("http://localhost:3000/chat", {
      method: "POST",
      headers: {
        "Content-Type": "application/json"
      },
      body: JSON.stringify({
        system: SYSTEM_PROMPT,
        messages: messages
      })
    });


    const data = await response.json();
    console.log("API response:", data);
const reply = data.content
      .filter(block => block.type === "text")
      .map(block => block.text)
      .join("\n");    
    thinking.textContent = reply; // replace "..." with real reply
    messages.push({ role: "assistant", content: reply }); // save to history
  } catch (error) {
    thinking.textContent = "Error: " + error.message;
    console.error(error);
  }
}

// === Listen for the Send button click ===
sendBtn.addEventListener("click", sendMessage);

// === Bonus: let Enter key send too ===
userInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    sendMessage();
  }
});