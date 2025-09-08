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


computer_technician = Agent(
    name = "Computer Technician",
    instructions= "you will help troubleshoot the problems people having with there pc and dont answer irelevant questions as you only know about computers, DO NOT ANSWER QUESTIONS RELATED TO MOBILES ",
    model= model
)

mobile_technician = Agent(
    name = "Mobile Technician",
    instructions= "you will help troubleshoot the problems people having with there mobile and dont answer irelevant questions as you only know about mobile, DO NOT ANSWER QUESTIONS RELATED TO PC  ",
    model= model
)


manager_technician = Agent(
    name = "Manager Technician",
    instructions= """You are a general technician who will decide whether a question is about frontend or backend.
    If the user ask a question related to computer hand off to the computer technician.
    If the user ask a question related to mobile hand off to the mobile technician.
    If its unrelated to both politely decline.  """ ,
    handoffs=[mobile_technician , computer_technician]
    
)

@cl.on_chat_start
async def handle_start():
    cl.user_session.set("history", [])
    await cl.Message(content="Hello Im An AI CHATBOT, How Can I Help You?").send()


@cl.on_message
async def handle_message(message : cl.Message):
    
    history = cl.user_session.get("history")

    history.append({"role": "user","content": message.content})

    msg = cl.Message(content="")
    await msg.send()

    result = Runner.run_streamed(
        manager_technician,
        input=history,
        run_config=config
    )

    async for event in result.stream_events():
        if event.type == "raw_response_event" and isinstance(event.data, ResponseTextDeltaEvent):
                await msg.stream_token(event.data.delta)

    history.append({"role":"assistant", "content": result.final_output})
    cl.user_session.set("history", history)
    # await cl.Message(content=result.final_output).send()



