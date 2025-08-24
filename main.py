import os
from dotenv import load_dotenv
from agents import Agent, Runner, OpenAIChatCompletionsModel , AsyncOpenAI
from openai.types.responses import ResponseTextDeltaEvent
from agents.run import RunConfig

import chainlit as cl

load_dotenv()


API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise RuntimeError("KEY NOT FOUND")

external_client = AsyncOpenAI(
    api_key = API_KEY,
    base_url = "https://generativelanguage.googleapis.com/v1beta/openai/"
)

model = OpenAIChatCompletionsModel(
    model=  'gemini-2.0-flash', 
    openai_client = external_client,
)

config = RunConfig(
    model= model,
    model_provider= external_client,
    tracing_disabled= True
)


agent = Agent(
    name = "Computer Technician",
    instructions= "you will help troubleshoot the problems people having with there pc and dont answer irelevant questions as you only know about computers ",
    model= model
)

@cl.on_chat_start
async def handle_start():
    cl.user_session.set("history", [])
    await cl.Message(content="Hello from Ahmed's AI CHATBOT, How can i help you").send()


@cl.on_message
async def handle_message(message : cl.Message):
    
    history = cl.user_session.get("history")

    history.append({"role": "user","content": message.content})

    msg = cl.Message(content="")
    await msg.send()

    result = Runner.run_streamed(
        agent,
        input=history,
        run_config=config
    )

    async for event in result.stream_events():
        if event.type == "raw_response_event" and isinstance(event.data, ResponseTextDeltaEvent):
                await msg.stream_token(event.data.delta)

    history.append({"role":"assistant", "content": result.final_output})
    cl.user_session.set("history", history)
    # await cl.Message(content=result.final_output).send()



