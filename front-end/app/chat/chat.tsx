import { useRef, useState, useEffect } from "react";
import styles from "./ChatPage.module.css";

// ── Types ─────────────────────────────────────────────────────────────────────
interface Message {
  id: number;
  role: "bot" | "user";
  text: string;
  time: string;
}

type ResponseKey = "default" | "greet" | "jobs" | "resume" | "skills" | "apply";

// ── Constants ─────────────────────────────────────────────────────────────────
const BOT_NAME = "TalentBridge AI";

const QUICK_REPLIES: string[] = [
  "What jobs are available?",
  "How does resume screening work?",
  "What skills are in demand?",
  "How do I apply?",
];


async function getBotResponse(userText: string): Promise<void> {
  try {
    const lower = userText.toLowerCase();
    const queryParam = encodeURIComponent(lower);
    // Fetch from backend
    const res = await fetch(`http://127.0.0.1:8000/chat?q=${queryParam}`);

    // Convert response to JSON
    const data = await res.json();

    console.log(data, "dataaa");

    return data.message;
  } catch (err) {
    console.error(err);
  }
}

function getTime(): string {
  return new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}

// ── Markdown-lite renderer ────────────────────────────────────────────────────
function renderText(text: string) {
  return text.split("\n").map((line, i, arr) => {
    const parts = line.split(/\*\*(.*?)\*\*/g).map((part, j) =>
      j % 2 === 1 ? <strong key={j}>{part}</strong> : part
    );
    return (
      <span key={i}>
        {parts}
        {i < arr.length - 1 && <br />}
      </span>
    );
  });
}

// ── Sub-components ────────────────────────────────────────────────────────────
function TypingIndicator() {
  return (
    <div className={styles.messageRow}>
      <div className={styles.avatar} data-bot="true">⬡</div>
      <div className={`${styles.bubble} ${styles.botBubble} ${styles.typing}`}>
        <span /><span /><span />
      </div>
    </div>
  );
}

function MessageBubble({ msg }: { msg: Message }) {
  const isBot = msg.role === "bot";
  return (
    <div className={`${styles.messageRow} ${isBot ? "" : styles.userRow}`}>
      {isBot && <div className={styles.avatar} data-bot="true">⬡</div>}
      <div className={`${styles.bubble} ${isBot ? styles.botBubble : styles.userBubble}`}>
        {renderText(msg.text)}
        <span className={styles.timestamp}>{msg.time}</span>
      </div>
      {!isBot && <div className={styles.avatar} data-bot="false">U</div>}
    </div>
  );
}

// ── Main Component (default export — required by React Router 7) ──────────────
export default function Chat() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState<string>("");
  const [isTyping, setIsTyping] = useState<boolean>(false);
  const [isFocused, setIsFocused] = useState<boolean>(false);

  const bottomRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);
  const nextId = useRef<number>(2);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, isTyping]);

  async function sendMessage(text: string): Promise<void> {
    const trimmed = text.trim();
    if (!trimmed || isTyping) return;

    const userMsg: Message = {
      id: nextId.current++,
      role: "user",
      text: trimmed,
      time: getTime(),
    };

    setMessages((prev) => [...prev, userMsg]);
    setInput("");
    setIsTyping(true);
    const botText = await getBotResponse(trimmed);
    setMessages((prev) => [
      ...prev,
      { id: nextId.current++, role: "bot", text: botText, time: getTime() },
    ]);
    setIsTyping(false);
  }

  function handleKeyDown(e: React.KeyboardEvent<HTMLTextAreaElement>): void {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendMessage(input);
    }
  }

  function handleQuickReply(text: string): void {
    sendMessage(text);
    inputRef.current?.focus();
  }

  return (
    <div className={styles.page}>
      <div className={styles.bgGrid} />
      <div className={styles.bgGlow} />

      <div className={styles.chatWindow}>

        {/* ── Header ── */}
        <div className={styles.header}>
          <div className={styles.headerLeft}>
            <div className={styles.headerIcon}>⬡</div>
            <div>
              <div className={styles.headerTitle}>{BOT_NAME}</div>
              <div className={styles.headerStatus}>
                <span className={styles.statusDot} />
                Online · RAG-powered · Groq LLM
              </div>
            </div>
          </div>
          <div className={styles.headerBadge}>AI</div>
        </div>

        {/* ── Messages ── */}
        <div className={styles.messages}>
          {messages.map((msg) => (
            <MessageBubble key={msg.id} msg={msg} />
          ))}
          {isTyping && <TypingIndicator />}
          <div ref={bottomRef} />
        </div>

        {/* ── Quick replies ── */}
        {messages.length <= 2 && !isTyping && (
          <div className={styles.quickReplies}>
            {QUICK_REPLIES.map((qr) => (
              <button
                key={qr}
                className={styles.quickBtn}
                onClick={() => handleQuickReply(qr)}
              >
                {qr}
              </button>
            ))}
          </div>
        )}

        {/* ── Input bar ── */}
        <div className={`${styles.inputBar} ${isFocused ? styles.inputFocused : ""}`}>
          <textarea
            ref={inputRef}
            className={styles.input}
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={handleKeyDown}
            onFocus={() => setIsFocused(true)}
            onBlur={() => setIsFocused(false)}
            placeholder="Ask about jobs, skills, or how to apply..."
            rows={1}
            disabled={isTyping}
          />
          <button
            className={styles.sendBtn}
            onClick={() => sendMessage(input)}
            disabled={!input.trim() || isTyping}
            aria-label="Send message"
          >
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5">
              <path d="M22 2L11 13M22 2L15 22l-4-9-9-4 20-7z" />
            </svg>
          </button>
        </div>

        <div className={styles.footer}>
          Powered by Groq LLM · LangChain RAG · TalentBridge AI © 2026
        </div>

        {/* ── Quick Resume Upload ── */}
<div className={styles.quickUpload}>
  <input
    type="file"
    accept=".pdf,.docx,.doc"
    id="resumeInput"
    style={{ display: "none" }}
    onChange={async (e) => {
      const file = e.target.files?.[0];
      if (!file) return;

      // Validate
      const ext = file.name.split(".").pop()?.toLowerCase();
      if (!["pdf", "docx", "doc"].includes(ext || "")) {
        alert("Only PDF and DOCX files are accepted.");
        return;
      }
      if (file.size > 5 * 1024 * 1024) {
        alert("File too large. Maximum size is 5MB.");
        return;
      }

      // Upload
      const formData = new FormData();
      formData.append("file", file);

      try {
        const res = await fetch("http://localhost:8000/upload", {
          method: "POST",
          body: formData,
        });
        if (!res.ok) throw new Error("Upload failed");
        const data = await res.json();

        // Add success message in chat
        setMessages((prev) => [...prev, {
          id: nextId.current++,
          role: "bot",
          text: `✅ **Resume received!**\n\nYour file **${data.filename}** has been uploaded. Our model will analyze your skills shortly. Our team will reach out within 48 hours!`,
          time: getTime(),
        }]);
      } catch {
        alert("Upload failed. Please try again.");
      }

      // Reset input so same file can be re-uploaded if needed
      e.target.value = "";
    }}
  />
  <label htmlFor="resumeInput" className={styles.uploadFooterBtn}>
    📄 Upload Resume
  </label>
</div>

      </div>
    </div>
  );
}
