from langgraph.graph import START,END,StateGraph
from typing import TypedDict,List,Annotated
from pydantic import BaseModel, Field
import operator
from dotenv import load_dotenv
from langchain_groq import ChatGroq

essay="""Cricket is one of the most popular sports in the world, especially in countries like India, Australia,
 and England. It is played between two teams of eleven players each on a large field with a bat and ball. 
 The main objective of the game is to score more runs than the opposing team. Cricket is known for its 
 excitement, teamwork, and sportsmanship.There are different formats of cricket, such as Test matches, o
 ne Day Internationals (ODIs), and Twenty20 (T20) matches. Each format has its own style and level of 
 excitement. T20 cricket is very fast-paced and entertaining, while Test cricket is considered the true 
 test of a player’s skill and patience.Cricket teaches many valuable lessons, including discipline, h
 ard work, leadership, and cooperation. Famous cricketers like Sachin Tendulkar and Virat Kohli 
 inspire millions of young players around the world.In many countries, cricket is more than just a sport; 
 it is an emotion that brings people together. Fans celebrate victories with great enthusiasm and support 
 their teams with passion. Cricket continues to unite people across cultures and generations."""

class feedback(BaseModel):
    feedback : str = Field(description="Feedback details from state")
    score : int =Field(ge=0,le=10,description="Value should be in 0 to 10 range")

load_dotenv()
model=ChatGroq(model="llama-3.3-70b-versatile")
structures_model=model.with_structured_output(feedback)
#res=structures_model.invoke(essay)

#print(res.score)

class lang_quality(TypedDict):
    essay : str
    essay_depth_feedback : str
    essay_lang_feedback : str
    

    essay_thought_feedback : str
    score : Annotated[List[int],operator.add]
    final_summary : str
    avg_score : float
    
graph=StateGraph(lang_quality)

def eval_thought(state:lang_quality) -> lang_quality :
    thought=structures_model.invoke(f"""Evaluate the thought of the essay content given below and 
                             give a score in the range 0 to 10 {state["essay"]}""")
    return {"essay_thought_feedback" : thought.feedback, "score" : [thought.score]}

def eval_depth(state:lang_quality) -> lang_quality :
    depth=structures_model.invoke(f"""Evaluate the depth of the essay content given below and 
                             give a score in the range 0 to 10 {state["essay"]}""")
    return {"essay_depth_feedback" : depth.feedback, "score" : [depth.score]}
    

def eval_analysis(state:lang_quality) -> lang_quality :
    lang=structures_model.invoke(f"""Evaluate the language of the essay content given below and 
                             give a score in the range 0 to 10 {state["essay"]}""")
    return {"essay_lang_feedback" : lang.feedback, "score" : [lang.score]}


def final_eval(state:lang_quality) -> lang_quality:
    final_score=(sum(state["score"])/len(state["score"]))
    final_summary=structures_model.invoke(f"""Give final summary on essay based on laguage feddback:{state["essay_lang_feedback"]}
                                        , depth of topic feedback:{state["essay_depth_feedback"]}, 
                                        thought of the essay feedback:{state["essay_thought_feedback"]}""")
    return {"final_summary":final_summary.feedback, "avg_score":final_score}

graph.add_node("eval_thought",eval_thought)
graph.add_node("eval_analysis",eval_analysis)
graph.add_node("eval_depth",eval_depth)
graph.add_node("final_eval",final_eval)

graph.add_edge(START,"eval_thought")
graph.add_edge(START,"eval_depth")
graph.add_edge(START,"eval_analysis")

graph.add_edge("eval_thought","final_eval")
graph.add_edge("eval_depth","final_eval")
graph.add_edge("eval_analysis","final_eval")

graph.add_edge("final_eval",END)

wf=graph.compile()

res=wf.invoke({"essay":essay})

print(res)

