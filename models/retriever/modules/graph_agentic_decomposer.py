import mog_telemetry as telemetry
import json_repair
from  ...utils import call_llm_api, logger

class GraphAgenticDecomposer:
    def __init__(self, dataset_name, config):
        self.config = config
        retrieval = getattr(config, "retrieval", None)
        options = {"thinking": False} if getattr(retrieval, "flash_final_reasoning", False) else {}
        self.llm_client = call_llm_api.LLMCompletionCall(config.output.results_dir, **options)
        self.dataset_name = dataset_name
            
    def read_schema(self, schema_path: str) -> str:
        with open(schema_path, encoding="utf-8") as f:
            schema = f.read()
        return schema
    
    def prompt_format(self, schema: str, question: str) -> str:
        return f"""
        You are a professional question decomposition expert specializing in multi-hop reasoning.
        Given the following schema and the question, decompose the complex question into the necessary number of focused sub-questions.
        
        CRITICAL REQUIREMENTS:
        1. Decompose into the MINIMUM number of sub-questions necessary to answer the original question.
        2. Each sub-question must be:
           - As SIMPLE and DIRECT as possible
           - Specific and focused on a single fact or relationship by identifying all entities, relationships, and reasoning steps needed
           - Answerable independently with the given schema
           - Explicitly reference entities and relations from the original question
           - Designed to retrieve relevant knowledge for the final answer
           - Non-redundant and non-overlapping with other sub-questions
        3. Output sub-questions in a logical sequential order that builds toward the final answer.
        4. For simple questions, return the original question as a single sub-question in a JSON array.
        5. Return a JSON array of strings, each string being a sub-question.

        Graph Schema:
        {schema}

        Question: {question}

        Example for complex question:
        Original: "Which film has the director died earlier, Ethnic Notions or Gordon Of Ghost City?"
        Sub-questions:
        [
            {{"sub-question": "Who is the director of Ethnic Notions?"}},
            {{"sub-question": "Who is the director of Gordon Of Ghost City?"}},
            {{"sub-question": "When did the director of Ethnic Notions die?"}},
            {{"sub-question": "When did the director of Gordon Of Ghost City die?"}}
        ]

        Example for simple question:
        Original: "What is the capital of France?"
        Sub-questions:
        [
            {{"sub-question": "What is the capital of France?"}}
        ]
        """
    
    def decompose(self, question: str, schema_path: str) -> dict:
        schema = self.read_schema(schema_path)
        prompt = self.prompt_format(schema, question)
        response = self.llm_client.call_api(prompt)
        content = json_repair.loads(response)

        if isinstance(content, list):
            content = {
                "sub_questions": content
            }
        
        return content  

    def question_decomposition(self, question, schema_path):
        try:
            decomposition_result = self.decompose(question, schema_path)
            raw_questions = decomposition_result.get("sub_questions")
            if not isinstance(raw_questions, list) or not raw_questions:
                raise ValueError("Expected at least one sub-question")
            sub_questions = []
            for item in raw_questions:
                if isinstance(item, list) and len(item) == 1:
                    item = item[0]
                if isinstance(item, dict):
                    item = item.get("sub-question")
                if not isinstance(item, str) or not item.strip():
                    raise ValueError("Invalid sub-question")
                sub_questions.append(item.strip())
        except Exception as e:
            if telemetry.current() is not None:
                telemetry.current()["decomposition"].update(fallback=True, error=type(e).__name__)
            logger.warning(f"Using the original question after decomposition failed ({e})")
            sub_questions = [question]
        for index, sub_question in enumerate(sub_questions, start=1):
            logger.info(f"Sub-question {index}: {sub_question}")
        return sub_questions
