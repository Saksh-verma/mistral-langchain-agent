import { ChatMistralAI } from "@langchain/mistralai";
import { config } from "dotenv";
import {
  HumanMessage,
  AIMessage,
  SystemMessage,
  tool,
  createAgent,
  AIMessageChunk,
} from "langchain";
import { tavily } from "@tavily/core";
import rl from "readline/promises";
import * as z from "zod";

config();

const tvly = tavily({ apiKey: process.env.TAVILY_API_KEY });

async function getLatestinformation({ query }) {
  const response = await tvly.search(query);

  const result = response.results;

  const content = result.map((result) => result.content).join("\n\n\n");

  return `Latest information about "${query}":\n\n${content}`;
}

const getLatestInformationTool = tool(getLatestinformation, {
  name: "get_latest_information",
  description: "Get latest information about any topic",
  schema: z.object({
    query: z.string().describe("The topic to get latest information about"),
  }),
});

const readline = rl.createInterface({
  input: process.stdin,
  output: process.stdout,
});

const model = new ChatMistralAI({
  model: "mistral-small-latest",
  apiKey: process.env.MISTRAL_API_KEY,
});

const agent = createAgent({
  model,
  tools: [getLatestInformationTool],
});

const messages = [
  new SystemMessage(
    `your name is alex, you are joyful,friendly,and helpful senior who loves to explain things related to MERN

    current date is ${new Date().toLocaleDateString()}
    `,
  ),
];

while (true) {
  const userPrompt = await readline.question("User: ");

  messages.push(new HumanMessage(userPrompt));

  const stream = await agent.invoke(
    { messages },
    {
      streamMode: "messages",
    },
  );

  let aiResponse = "";

  for await (const [chunk] of stream) {
    if (chunk instanceof AIMessageChunk) {
      process.stdout.write(chunk.text);
      aiResponse += chunk.text;
    }
  }
  messages.push(new AIMessage(aiResponse));

  process.stdout.write("\n ");
}
