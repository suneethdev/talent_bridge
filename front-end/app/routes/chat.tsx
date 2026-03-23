import ChatPage  from "~/chat/chat";

export function meta({}) {
  return [
    { title: "Chat" },
  ];
}

export default function ChatRoute() {
  return <ChatPage />;
}
