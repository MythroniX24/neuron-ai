"""
Conversation Manager — manages multi-turn conversation state.

Integrates with:
- ContinuumModel for generation
- PersistentMemoryBank for long-term topic retention
- ChatTemplate for proper formatting
- State serialization for app lifecycle
"""

import os
import json
import torch
from typing import Dict, Optional, Generator

from continuum.conversation.template import ChatTemplate, Conversation, Message, Role
from continuum.tools.calculator import extract_calc_calls, execute_calc
from continuum.model.model import ContinuumModel
# ⚡ FIX: ContinuumInference is imported LAZILY inside __init__ (see below).
# engine.py imports continuum.conversation.template at module level, so a
# top-level `from continuum.inference.engine import ContinuumInference` here
# created a circular import that failed whenever continuum.inference was
# imported first (e.g. pytest collecting inference/test_engine.py):
#   ImportError: cannot import name 'ContinuumInference' from partially
#   initialized module 'continuum.inference.engine'


class ConversationManager:
    """
    End-to-end conversation manager for Continuum SLM.
    
    Handles multi-turn conversations with:
    - Chat template formatting
    - State persistence between turns
    - PMB-based long-term memory
    - System prompt management
    - Token streaming
    
    Usage:
        manager = ConversationManager(model, tokenizer)
        
        # Single turn
        response = manager.chat("Hello!")
        
        # Multi-turn (state carried automatically)
        response2 = manager.chat("What did I just say?")
        
        # Streaming
        for token in manager.chat_stream("Tell me a story"):
            print(token, end="")
        
        # Save state
        manager.save("conversation_state.pt")
    """
    
    def __init__(
        self,
        model: ContinuumModel,
        tokenizer,
        system_prompt: Optional[str] = None,
        device: str = "cpu",
        quantize: bool = False,
        use_compile: bool = True,
        max_history_turns: int = 10,
        max_context_length: int = 2048,
        enable_tools: bool = True,
        max_tool_calls: int = 2,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        # Calculator tool loop: if the model writes calc(...) the runtime runs
        # the safe calculator and feeds the result back (up to 2 calls/turn).
        self.enable_tools = enable_tools
        self.max_tool_calls = max_tool_calls
        
        # ⚡ FIX: use the SAME system prompt the model was trained with.
        # Training injects DEFAULT_SYSTEM_PROMPT for every conversation, so a
        # different prompt here is a pure train/inference mismatch.
        from continuum.conversation.template import DEFAULT_SYSTEM_PROMPT
        self.system_prompt = system_prompt or DEFAULT_SYSTEM_PROMPT
        
        self.max_history_turns = max_history_turns
        self.max_context_length = max_context_length
        
        # Create inference engine (lazy import — breaks the module-level
        # circular import between engine.py and the conversation package)
        from continuum.inference.engine import ContinuumInference
        self.engine = ContinuumInference(
            model=model,
            tokenizer=tokenizer,
            device=device,
            quantize=quantize,
            use_compile=use_compile,
        )
        
        # Current conversation
        self.conversation = Conversation(
            system_prompt=self.system_prompt,
            max_history_turns=max_history_turns,
        )
        
        # Generation parameters. A 100M model drifts into loops at high
        # temperature, so default a little cooler and penalise repeats.
        self.temperature = 0.7
        self.top_k = 40
        self.top_p = 0.9
        self.max_new_tokens = 512
        self.repetition_penalty = 1.1
    
    def chat(
        self,
        message: str,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        **kwargs,
    ) -> str:
        """
        Single chat turn (non-streaming).
        
        Args:
            message: User's message
            max_new_tokens: Max tokens to generate
            temperature: Sampling temperature
        
        Returns:
            Assistant's response text
        """
        # Add user message
        self.conversation.add_user_message(message)
        turn_start = len(getattr(self.engine, "conversation_tokens", []) or [])

        # ⚡ FIX: The engine keeps O(1) recurrent state across turns. Re-sending the
        # FULL transcript every turn double-counted the whole history (it lived once
        # in the model state AND again in the prompt) and made context grow
        # unboundedly — defeating the architecture's core design goal. When the
        # engine already holds conversation state, send ONLY the new turn; use the
        # full formatted prompt on a cold start.
        has_active_state = (
            getattr(self.engine, "glt_states", None) is not None
            and len(getattr(self.engine, "conversation_tokens", [])) > 0
        )
        if has_active_state:
            prompt = self._next_turn_prompt(message)
        else:
            prompt = self.conversation.get_prompt(add_generation_prompt=True)

        gen_kwargs = dict(
            max_new_tokens=max_new_tokens if max_new_tokens is not None else self.max_new_tokens,
            # ⚡ QUALITY: temperature=0.0 is a valid greedy request. The old
            # `temperature or self.temperature` replaced 0.0 with 0.7.
            temperature=self.temperature if temperature is None else temperature,
            top_k=kwargs.get("top_k", self.top_k),
            top_p=kwargs.get("top_p", self.top_p),
            repetition_penalty=kwargs.get("repetition_penalty", self.repetition_penalty),
            stream=False,
        )

        # Generate response
        response = self.engine.generate(prompt, **gen_kwargs)
        response = self.conversation.template.parse_response(response)

        # Calculator tool loop: run calc(...) calls and continue the same turn.
        tool_calls_used = 0
        while self.enable_tools and tool_calls_used < self.max_tool_calls:
            calls = extract_calc_calls(response)
            if not calls:
                break
            # Record the assistant's tool-call turn in the transcript.
            self.conversation.add_assistant_message(response)
            tool_contents = []
            for expr, _start, _end in calls:
                if tool_calls_used >= self.max_tool_calls:
                    break
                tool_calls_used += 1
                result = execute_calc(expr)
                tool_contents.append(result)
                self.conversation.add_tool_message(result)
            if not tool_contents:
                break
            cont_prompt = self._tool_continuation_prompt(tool_contents)
            response = self.engine.generate(cont_prompt, **gen_kwargs)
            response = self.conversation.template.parse_response(response)

        # Add final assistant response to conversation history
        self.conversation.add_assistant_message(response)

        # Write this turn's content into PMB once, after the turn is complete.
        try:
            new_tokens = list(getattr(self.engine, "conversation_tokens", []) or [])[turn_start:]
            if new_tokens:
                self.engine.write_pmb_from_tokens(new_tokens)
        except Exception:
            pass

        return response

    @staticmethod
    def _tool_continuation_prompt(tool_contents):
        """Prompt that feeds tool results back and opens the next assistant turn."""
        tool_parts = [
            f"{ChatTemplate.TOOL_START_TOKEN}\n{content}\n{ChatTemplate.TOOL_END_TOKEN}"
            for content in tool_contents
        ]
        return "\n" + "\n".join(tool_parts) + f"\n{ChatTemplate.ASSISTANT_TOKEN}\n"
    
    def chat_stream(
        self,
        message: str,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        **kwargs,
    ) -> Generator[str, None, None]:
        """
        Streaming chat turn.
        
        Yields tokens one at a time.
        """
        # With tools enabled the assistant may need to pause and call the
        # calculator, so run the full tool-aware chat and yield the final text.
        # (Token streaming without tools keeps the old fast streaming path.)
        if self.enable_tools:
            yield self.chat(message, max_new_tokens=max_new_tokens,
                            temperature=temperature, **kwargs)
            return

        # Add user message
        self.conversation.add_user_message(message)
        turn_start = len(getattr(self.engine, "conversation_tokens", []) or [])
        
        # ⚡ FIX: The engine keeps O(1) recurrent state across turns. Re-sending the
        # FULL transcript every turn double-counted the whole history (it lived once
        # in the model state AND again in the prompt) and made context grow
        # unboundedly — defeating the architecture's core design goal. When the
        # engine already holds conversation state, send ONLY the new turn; use the
        # full formatted prompt on a cold start.
        has_active_state = (
            getattr(self.engine, "glt_states", None) is not None
            and len(getattr(self.engine, "conversation_tokens", [])) > 0
        )
        if has_active_state:
            prompt = self._next_turn_prompt(message)
        else:
            prompt = self.conversation.get_prompt(add_generation_prompt=True)
        
        # Generate streaming response
        collected_tokens = []
        for token in self.engine.generate(
            prompt,
            max_new_tokens=max_new_tokens if max_new_tokens is not None else self.max_new_tokens,
            temperature=self.temperature if temperature is None else temperature,
            top_k=kwargs.get("top_k", self.top_k),
            top_p=kwargs.get("top_p", self.top_p),
            repetition_penalty=kwargs.get("repetition_penalty", self.repetition_penalty),
            stream=True,
        ):
            collected_tokens.append(token)
            yield token
        
        # Parse and add to history
        full_response = "".join(collected_tokens)
        parsed = self.conversation.template.parse_response(full_response)
        self.conversation.add_assistant_message(parsed)
        try:
            new_tokens = list(getattr(self.engine, "conversation_tokens", []) or [])[turn_start:]
            if new_tokens:
                self.engine.write_pmb_from_tokens(new_tokens)
        except Exception:
            pass
    
    @staticmethod
    def _next_turn_prompt(message: str) -> str:
        """Prompt for a follow-up turn when the engine holds the state.

        ⚡ FIX (train/inference mismatch): ChatTemplate joins turns with a
        newline, so training text is `<|end|>\n<|user|>\n...`. The old
        follow-up prompt started directly at `<|user|>`, so every turn after
        the first was missing the separator newline the model was trained on.
        """
        return (
            f"\n{ChatTemplate.USER_TOKEN}\n{message}\n{ChatTemplate.END_TOKEN}\n"
            f"{ChatTemplate.ASSISTANT_TOKEN}\n"
        )

    def new_conversation(self, system_prompt: Optional[str] = None):
        """Start a new conversation, resetting state."""
        if system_prompt:
            self.system_prompt = system_prompt
        self.conversation = Conversation(
            system_prompt=self.system_prompt,
            max_history_turns=self.max_history_turns,
        )
        self.engine.start_conversation()
    
    def save_state(self, path: str):
        """Save full conversation state (messages + model states + PMB)."""
        state_dict = self.engine.get_state_dict()
        
        state = {
            "conversation": self.conversation.to_dict(),
            "model_state": state_dict if state_dict is not None else None,
            "config": {
                "temperature": self.temperature,
                "top_k": self.top_k,
                "top_p": self.top_p,
                "max_new_tokens": self.max_new_tokens,
            },
        }
        
        torch.save(state, path)
        file_size_kb = os.path.getsize(path) / 1024
        return f"Saved to {path} ({file_size_kb:.0f} KB, {len(self.conversation.history)} turns)"
    
    def load_state(self, path: str):
        """Load conversation state from disk."""
        if path.endswith(".pt"):
            state = torch.load(path, map_location=self.device, weights_only=False)
            
            if "conversation" in state:
                self.conversation = Conversation.from_dict(state["conversation"])
            
            if "model_state" in state and state["model_state"]:
                # The saved file is a wrapper (conversation + model_state +
                # config), not the engine's flat state — load through the dict
                # path. resume_conversation() expects the flat engine format.
                self.engine.load_state_dict(state["model_state"])            
            if "config" in state:
                self.temperature = state["config"].get("temperature", self.temperature)
                self.top_k = state["config"].get("top_k", self.top_k)
                self.top_p = state["config"].get("top_p", self.top_p)
            
            return f"Loaded conversation ({len(self.conversation.history)} turns)"
        
        elif path.endswith(".json"):
            with open(path, "r") as f:
                data = json.load(f)
            self.conversation = Conversation.from_dict(data)
            return f"Loaded conversation ({len(self.conversation.history)} turns)"
        
        raise ValueError(f"Unknown format: {path}")
    
    def get_stats(self) -> Dict:
        """Get conversation and model statistics."""
        stats = {
            "num_turns": len(self.conversation.history),
            "system_prompt": self.system_prompt[:50] + "...",
            "temperature": self.temperature,
            "max_new_tokens": self.max_new_tokens,
        }
        
        # Add model stats
        engine_stats = self.engine.get_stats()
        stats.update(engine_stats)
        
        return stats
    
    def set_presets(self, preset: str = "balanced"):
        """
        Set generation parameters from preset.
        
        Presets:
        - 'creative': High temperature, diverse
        - 'balanced': Medium temperature
        - 'precise': Low temperature, focused
        """
        presets = {
            "creative": {"temperature": 0.95, "top_k": 60, "top_p": 0.95, "max_new_tokens": 512},
            "balanced": {"temperature": 0.8, "top_k": 40, "top_p": 0.90, "max_new_tokens": 512},
            "precise": {"temperature": 0.4, "top_k": 20, "top_p": 0.85, "max_new_tokens": 256},
        }
        params = presets.get(preset, presets["balanced"])
        self.temperature = params["temperature"]
        self.top_k = params["top_k"]
        self.top_p = params["top_p"]
        self.max_new_tokens = params["max_new_tokens"]
