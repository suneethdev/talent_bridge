import type { Route } from "./+types/home";
import { HomePage } from "~/home/home";

export function meta({}: Route.MetaArgs) {
  return [
    { title: "Talent Bridge App" },
    { name: "description", content: "Welcome to Talent Bridge app!" },
  ];
}

export default function Home() {
  return <HomePage />;
}
