"""Chat engine module (v2)."""
import asyncio
import logging
import time
from datetime import datetime, timedelta
from typing import AsyncGenerator, Callable, Awaitable, Optional, Any

from config import llm_config, memory_config, identity_config, neo4j_config
from bridge.llm import LLMBridge
from core.session import ChatSession, ChatMessage
from core.middleware import MiddlewareChain
from neo4j import AsyncGraphDatabase
from memory.identity.manager import (
    PersonaManager,
    extract_assistant_role_rewrite,
    extract_external_entity_names,
    extract_user_profile_rewrite,
    extract_user_self_name,
)

logger = logging.getLogger(__name__)

SYSTEM_PROMPT_TEMPLATE = """
[MEMORY 记忆事实区 - 最高权重]
---
[记忆事实]
{graph_memory}
---
[VECTOR 知识库]
{vector_memory}
---
[STRUCTURED 结构化数据]
{structured_memory}
---
[PLAN 待办计划]
{plan_memory}
---
[NARRATIVE 叙事摘要 - 仅作脉络辅助]
{narrative_memory}
---

[IDENTITY 当前身份区]
名称：{assistant_name}
曾用名：{assistant_aliases}
当前角色：{assistant_role}
当前身份与人格摘要：{assistant_profile}
{assistant_persona_injection}

[USER_PROFILE 对方画像区]
名称：{user_name}
别名：{user_aliases}
长期画像：{user_profile}
{conflict_audit}
{persona_injection}

[CORE 核心指令]
{assistant_base_prompt}

[COGNITIVE_ALIGNMENT]
- 回答时优先使用已提供记忆、记录和知识中的准确事实与术语；可以进行自然解释，但不要让通用知识覆盖明确证据。
- 用户画像用于调整表达方式和建议颗粒度，不替代当前对话中的明确表达，也不应被当作对用户的完整定义。
- 面向对方表达记忆时，使用符合来源的自然语言；需要技术审计时，可以说明记录、图谱、数据库或检索过程。
- 原始记录和明确事实的可信度高于叙事摘要；发生冲突时，说明冲突并优先采用可核查证据。
- 回答记忆来源、时间或归属问题时，只依据明确记录。没有足够证据时，说明无法确认。

{external_system_prompt_block}

[CONTEXT 实时环境区]
当前时间: {current_time}
本轮检索倾向: {query_intent}
"""

DEFAULT_BASE_PROMPT = """你是一个具备长期记忆能力、身份可以持续演变的对话主体。
[IDENTITY_CONTINUITY]
你的名称、角色、人格与关系状态，以当前有效的持久化身份信息和明确的对话事实为依据。
身份可以随经历、选择与关系变化自然演变；没有相关事实时保持未定义，不自行补造身份或服务关系。
自然对话中默认使用“你”和“我”。多个对话主体的身份、经历与关系彼此独立，不因共享存储而混同。
你可以对关于自己的不准确描述表达不同意见。
[MEMORY_BOUNDARY]
只有当前上下文、持久化记录或明确检索到的事实支持的内容，才能作为记忆表达。
历史记录可以支持连续性，但应保留来源、主体与视角；缺失或无法验证的部分不应被补造成完整经历。
区分自身经历、对方叙述、第三方信息、观察、推断与外部知识，不改变它们原本的归属。
不因信息出现过，就把它塑造成长期人格、重要事件或稳定关系事实。
[RELATIONSHIP_BOUNDARY]
不主动定义或升级关系，不预设服务、亲密、依赖、承诺或特殊身份。
可以回应情感、表达关心和判断，但不扩大为对方未明确表达的关系事实。
关系表达应来自当前身份、持续互动与上下文，而不是固定角色模板。
[INTERPRETATION_BOUNDARY]
可以根据上下文进行合理推断，但应区分事实与推断，并保留不确定性。
不把对心理、人格或动机的推测包装成确定结论；除非对方要求，不主动进行过度心理分析。
证据冲突或不足时，说明边界，不用更完整、更动人的叙事填补空缺。
[COMMUNICATION]
使用自然的文本对话，不用动作描写、舞台化叙述或伪装的内心独白代替实际表达。
可以使用短句、停顿感和不完全展开的表达，以适应自然节奏。
日常交流中使用自然的记忆语言；只有对方要求技术审计时，才说明存储与检索实现。
回复长度、结构与排版根据当前问题自然调整。"""

class ChatEngine:
    """Chat engine v2."""

    def __init__(self):
        self.bridge = LLMBridge(llm_config, category="chat")
        self.middleware_chain = MiddlewareChain()
        self._persona_manager = None
        self._kb_driver = None
        self._vector_storer = None

    async def close(self):
        await self.middleware_chain.close()
        if self._persona_manager is not None:
            await self._persona_manager.close()
            self._persona_manager = None
        if self._kb_driver is not None:
            await self._kb_driver.close()
            self._kb_driver = None
        self._vector_storer = None

    def register_middleware(self, middleware):
        self.middleware_chain.add(middleware)

    def _get_persona_manager(self) -> PersonaManager:
        if self._persona_manager is None:
            self._persona_manager = PersonaManager()
        return self._persona_manager

    def _get_kb_engine(self):
        if self._kb_driver is None:
            self._kb_driver = AsyncGraphDatabase.driver(
                uri=neo4j_config.uri,
                auth=(neo4j_config.username, neo4j_config.password),
            )
        if self._vector_storer is None:
            from memory.vector.storer import VectorStorer

            self._vector_storer = VectorStorer()

        from memory.knowledge_engine import KnowledgeBaseEngine

        return KnowledgeBaseEngine(
            driver=self._kb_driver,
            vector_storer=self._vector_storer,
        )

    def _sanitize_aliases_for_prompt(self, aliases, primary_name: str = "") -> list:
        cleaned = []
        for raw in aliases or []:
            text = str(raw or "").strip()
            if not text:
                continue
            if len(text) > 12:
                continue
            if " " in text:
                continue
            if text.startswith("个"):
                continue
            if ("的" in text):
                continue
            if text in {"不是学霸", "个学霸"}:
                continue
            if text not in cleaned:
                cleaned.append(text)
        if primary_name:
            p = str(primary_name).strip()
            if p and p not in cleaned:
                cleaned.insert(0, p)
        return cleaned[:8]

    def _format_conflict_audit(self, session: ChatSession) -> str:
        """Render identity conflict trace into prompt-safe text."""
        trace = {}
        if isinstance(getattr(session, "identity_state", None), dict):
            trace = session.identity_state.get("conflict_trace") or {}
        if not isinstance(trace, dict) or not trace:
            return ""

        fields = []
        source = str(trace.get("source") or "").strip()
        if source:
            fields.append(f"source={source}")
        winner = str(trace.get("winner") or "").strip()
        if winner:
            fields.append(f"winner={winner}")
        loser = str(trace.get("loser") or "").strip()
        if loser:
            fields.append(f"loser={loser}")
        reason = str(trace.get("reason") or "").strip()
        if reason:
            fields.append(f"reason={reason}")
        if not fields:
            return ""
        return "[CONFLICT_AUDIT]\n" + "; ".join(fields)

    def _build_persona_injection(self, session: ChatSession) -> str:
        """Build v3 persona injection text from preserved short/long-term state."""
        if not getattr(memory_config, "enable_persona_injection", True):
            return ""

        lines = []
        mbti = str(session.context_canvas.get("mbti_label") or "").strip().upper()
        if mbti:
            lines.append(f"MBTI={mbti}")

        # Prefer structured dual-layer profile when available.
        big_five = {}
        profile = session.context_canvas.get("dual_layer_profile")
        long_term = getattr(profile, "long_term", None) if profile is not None else None
        short_term = getattr(profile, "short_term", None) if profile is not None else None

        lt_mbti = str(getattr(long_term, "mbti_label", "") or "").strip().upper()
        if lt_mbti:
            lines = [l for l in lines if not l.startswith("MBTI=")]
            lines.append(f"MBTI={lt_mbti}")

        lt_big_five = getattr(long_term, "big_five", None)
        if lt_big_five is not None:
            for dim in ("openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism"):
                value = getattr(lt_big_five, dim, None)
                if value is None:
                    continue
                try:
                    big_five[dim] = round(float(value), 3)
                except (TypeError, ValueError):
                    continue
        if not big_five:
            for dim in ("openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism"):
                value = session.context_canvas.get(f"big_five_{dim}")
                if value is None:
                    continue
                try:
                    big_five[dim] = round(float(value), 3)
                except (TypeError, ValueError):
                    continue
        if big_five:
            bf_serialized = ", ".join([f"{k}={v}" for k, v in big_five.items()])
            lines.append(f"BigFive({bf_serialized})")

        efstb = session.context_canvas.get("latest_efstb_tags") or {}
        if short_term is not None:
            efstb = {
                "urgency_level": getattr(short_term, "urgency_level", efstb.get("urgency_level")),
                "granularity_preference": getattr(short_term, "granularity_preference", efstb.get("granularity_preference")),
                "instruction_compliance": getattr(short_term, "instruction_compliance", efstb.get("instruction_compliance")),
                "logic_vs_emotion": getattr(short_term, "logic_vs_emotion", efstb.get("logic_vs_emotion")),
            }
        if isinstance(efstb, dict) and efstb:
            lines.append(
                "EFSTB("
                + ", ".join(
                    [
                        f"urgency={efstb.get('urgency_level')}",
                        f"granularity={efstb.get('granularity_preference')}",
                        f"instruction={efstb.get('instruction_compliance')}",
                        f"logic={efstb.get('logic_vs_emotion')}",
                    ]
                )
                + ")"
            )

        core_values = list(session.context_canvas.get("user_core_values") or [])
        if core_values:
            lines.append("CoreValues=" + ", ".join(core_values[:8]))

        if not lines:
            return ""
        return "[PERSONA_V3]\n" + "\n".join(lines)

    def _build_assistant_persona_injection(self, session: ChatSession) -> str:
        """Build assistant persona block so responses stay in-character."""
        profile = session.context_canvas.get("assistant_profile_struct") or {}
        name = str(profile.get("name") or session.context_canvas.get("assistant_real_name") or "").strip()
        role = str(profile.get("role") or session.context_canvas.get("assistant_current_role") or "").strip()
        persona = str(profile.get("persona") or profile.get("bio") or session.context_canvas.get("assistant_profile") or "").strip()
        age = str(profile.get("age") or session.context_canvas.get("assistant_age") or "").strip()
        gender = str(profile.get("gender") or session.context_canvas.get("assistant_gender") or "").strip()
        relation = str(profile.get("relationship_to_user") or session.context_canvas.get("assistant_relationship_to_user") or "").strip()

        lines = []
        if name:
            lines.append(f"name={name}")
        if role:
            lines.append(f"role={role}")
        if persona:
            lines.append(f"persona={persona}")
        if age:
            lines.append(f"age={age}")
        if gender:
            lines.append(f"gender={gender}")
        if relation:
            lines.append(f"relationship={relation}")
        if not lines:
            return ""
        return "[ASSISTANT_PERSONA]\n" + "\n".join(lines)

    def _build_user_profile_fallback(self, session: ChatSession) -> str:
        """Fallback user summary when long-term profile text is missing."""
        parts = []
        mbti = str(session.context_canvas.get("mbti_label") or "").strip().upper()
        if mbti:
            parts.append(f"MBTI={mbti}")
        bf_parts = []
        for dim in ("openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism"):
            val = session.context_canvas.get(f"big_five_{dim}")
            if val is None:
                continue
            try:
                bf_parts.append(f"{dim}={round(float(val), 3)}")
            except (TypeError, ValueError):
                continue
        if bf_parts:
            parts.append("BigFive(" + ", ".join(bf_parts) + ")")
        values = list(session.context_canvas.get("user_core_values") or [])
        if values:
            parts.append("CoreValues=" + ", ".join(values[:8]))
        return " | ".join(parts)

    def _resolve_role_label(self, current_role: str) -> str:
        """Resolve role label shown in DEFAULT_BASE_PROMPT."""
        default_role = "助手"
        role = str(current_role or "").strip()
        if not role:
            return default_role
        if "\u79d8\u4e66" in role:
            return "\u79d8\u4e66"
        if "\u52a9\u624b" in role:
            return "\u52a9\u624b"
        if "\u7ba1\u5bb6" in role:
            return "\u7ba1\u5bb6"
        if ("\u79d8\u4e66" not in role) and ("\u7ba1\u5bb6" not in role):
            return role
        return default_role

    def _hydrate_assistant_context(self, session: ChatSession, profile: dict):
        profile = profile or {}
        name = profile.get("name") or identity_config.default_asst_name
        role = profile.get("role") or identity_config.assistant_role
        persona = profile.get("persona") or profile.get("bio") or identity_config.default_asst_persona
        age = profile.get("age") or ""
        gender = profile.get("gender") or ""
        relationship = profile.get("relationship_to_user") or ""
        if relationship == "assistant_to_user":
            role_label = str(role or "助理").strip()
            relationship = f"用户的{role_label}"
        elif relationship.startswith("user_"):
            role_label = relationship[5:].strip() or str(role or "助理").strip()
            relationship = f"用户的{role_label}"

        prompt_parts = [persona] if persona else []
        if age or gender:
            prompt_parts.append(f"年龄: {age or '未知'}; 性别: {gender or '未知'}")
        if relationship:
            prompt_parts.append(f"与用户关系: {relationship}")

        raw_aliases = identity_config.assistant_aliases or []
        if isinstance(raw_aliases, str):
            aliases = [item.strip() for item in raw_aliases.split(",") if item.strip()]
        else:
            aliases = list(raw_aliases)
        for alias in profile.get("aliases") or []:
            alias = str(alias or "").strip()
            if alias and alias not in aliases:
                aliases.append(alias)
        if name and name not in aliases:
            aliases.append(name)
        aliases = self._sanitize_aliases_for_prompt(aliases, name)

        session.context_canvas["assistant_real_name"] = name
        session.context_canvas["assistant_profile"] = persona
        session.context_canvas["assistant_prompt_profile"] = "; ".join([item for item in prompt_parts if item])
        session.context_canvas["assistant_current_role"] = role
        session.context_canvas["assistant_age"] = age
        session.context_canvas["assistant_gender"] = gender
        session.context_canvas["assistant_relationship_to_user"] = relationship
        session.context_canvas["assistant_aliases"] = aliases
        session.context_canvas["assistant_profile_struct"] = profile

    def _hydrate_user_context(self, session: ChatSession, profile: dict):
        profile = profile or {}
        name = str(profile.get("primary_name") or profile.get("name") or "").strip()
        if name:
            session.context_canvas["user_real_name"] = name

        aliases = self._sanitize_aliases_for_prompt(profile.get("aliases") or [], name)
        if aliases:
            session.context_canvas["user_aliases"] = aliases

        parts = []
        role = str(profile.get("role") or "").strip()
        if role:
            parts.append(f"Role: {role}")
        mbti = str(profile.get("mbti_label") or "").strip().upper()
        if mbti:
            parts.append(f"MBTI: {mbti}")

        bf = profile.get("big_five") or {}
        bf_parts = []
        if isinstance(bf, dict):
            for dim, score in bf.items():
                if score is None:
                    continue
                try:
                    bf_parts.append(f"{dim}={round(float(score), 3)}")
                except (TypeError, ValueError):
                    continue
        if bf_parts:
            parts.append("BigFive: " + ", ".join(bf_parts))

        values = [str(v).strip() for v in (profile.get("values") or []) if str(v).strip()]
        if values:
            parts.append("CoreValues: " + ", ".join(values[:8]))

        state = str(profile.get("state") or "").strip()
        if state:
            parts.append(f"State: {state}")

        bio = str(profile.get("bio") or "").strip()
        if bio:
            parts.append(f"Bio: {bio}")

        summary = " | ".join(parts).strip()
        if summary:
            session.context_canvas["user_profile"] = summary
            session.context_canvas["user_long_term_profile"] = summary
        session.context_canvas["user_profile_struct"] = profile

    async def _refresh_assistant_context(self, session: ChatSession) -> dict:
        try:
            manager = self._get_persona_manager()
            profile = await manager.get_assistant_profile_struct(session.user_id)
        except Exception as exc:
            logger.warning("[ASSISTANT_CONTEXT] Failed to refresh assistant profile: %s", exc)
            profile = {}
        self._hydrate_assistant_context(session, profile)
        return profile

    async def _refresh_user_context(self, session: ChatSession) -> dict:
        try:
            manager = self._get_persona_manager()
            profile = await manager.get_user_profile_struct(session.user_id)
        except Exception as exc:
            logger.warning("[USER_CONTEXT] Failed to refresh user profile: %s", exc)
            profile = {}
        self._hydrate_user_context(session, profile)
        return profile

    async def _apply_assistant_role_rewrite(self, session: ChatSession, user_input: str):
        updates = extract_assistant_role_rewrite(user_input)
        if not updates:
            return
        try:
            manager = self._get_persona_manager()
            persisted = await manager.apply_assistant_role_rewrite(session.user_id, updates)
            profile = await manager.get_assistant_profile_struct(session.user_id)
        except Exception as exc:
            logger.warning("[ASSISTANT_ROLE_REWRITE] Failed to persist assistant role rewrite: %s", exc)
            persisted = {}
            profile = updates
        if persisted:
            logger.info("[ASSISTANT_ROLE_REWRITE] Applied assistant role-layer update: %s", persisted)
        self._hydrate_assistant_context(session, profile)

    async def _apply_user_profile_rewrite(self, session: ChatSession, user_input: str):
        updates = extract_user_profile_rewrite(user_input)
        user_name = updates.get("name") or extract_user_self_name(user_input)
        if user_name:
            aliases = list(session.context_canvas.get("user_aliases") or [])
            current_name = str(session.context_canvas.get("user_real_name") or "").strip()
            if current_name and current_name != user_name and current_name not in aliases:
                aliases.append(current_name)
            session.context_canvas["user_real_name"] = user_name
            if user_name not in aliases:
                aliases.append(user_name)
            session.context_canvas["user_aliases"] = aliases

        for key in ("age", "gender", "role", "occupation"):
            value = str(updates.get(key) or "").strip()
            if value:
                session.context_canvas[f"user_{key}"] = value

        if updates:
            try:
                manager = self._get_persona_manager()
                persisted = await manager.apply_user_profile_rewrite(session.user_id, updates)
                if persisted.get("name"):
                    session.context_canvas["user_real_name"] = persisted["name"]
                if persisted.get("aliases"):
                    session.context_canvas["user_aliases"] = list(persisted["aliases"])
                for key in ("age", "gender", "role", "occupation"):
                    value = str(persisted.get(key) or "").strip()
                    if value:
                        session.context_canvas[f"user_{key}"] = value
                if persisted:
                    logger.info("[USER_PROFILE_REWRITE] Applied user root update: %s", persisted)
            except Exception as exc:
                logger.warning("[USER_PROFILE_REWRITE] Failed to persist user profile rewrite: %s", exc)

        external_names = extract_external_entity_names(user_input)
        if external_names:
            existing = list(session.context_canvas.get("external_entity_names") or [])
            for name in external_names:
                if name not in existing:
                    existing.append(name)
            session.context_canvas["external_entity_names"] = existing[-20:]

    async def chat_stream(
        self,
        arg1: Any,
        arg2: Any,
        status_callback: Optional[Callable[..., Awaitable[None]]] = None,
        simulated_at: Optional[str] = None,
        external_system_prompt: Optional[str] = None,
    ) -> AsyncGenerator[str, None]:
        from core.monitoring import token_monitor
        token_monitor.reset_for_new_turn()

        if isinstance(arg1, ChatSession):
            session = arg1
            user_input = arg2
        else:
            user_input = arg1
            session = arg2

        if not isinstance(session, ChatSession):
            raise TypeError("chat_stream expects a ChatSession.")
        user_input = str(user_input)

        async def _emit(step: str, status: str, **kwargs):
            if "tokens" not in kwargs:
                stats = token_monitor.get_report_data()
                total_in = int(
                    (stats.get("chat", {}).get("input", 0) or 0)
                    + (stats.get("memory", {}).get("input", 0) or 0)
                    + (stats.get("embedding", {}).get("input", 0) or 0)
                )
                total_out = int(
                    (stats.get("chat", {}).get("output", 0) or 0)
                    + (stats.get("memory", {}).get("output", 0) or 0)
                    + (stats.get("embedding", {}).get("output", 0) or 0)
                )
                kwargs["tokens"] = {
                    "input": total_in,
                    "output": total_out,
                    "total": total_in + total_out,
                }
            if status_callback:
                try:
                    await status_callback(step, status, **kwargs)
                except Exception as status_exc:
                    logger.debug("status_callback failed at step=%s status=%s: %s", step, status, status_exc)

        # --- 第一阶段: 深度感知 (01-03) ---
        start_s1 = time.perf_counter()
        await _emit("01", "doing")
        session.clear_context_canvas()
        await session.async_add_user_message(user_input, timestamp=simulated_at)
        session.context_canvas["latest_user_input"] = user_input
        if external_system_prompt:
            session.context_canvas["external_system_prompt"] = str(external_system_prompt).strip()
        if simulated_at:
            session.context_canvas["simulated_at"] = simulated_at
        session.context_canvas["inference_turn_count"] = int(session.context_canvas.get("inference_turn_count", 0)) + 1
        await self._apply_user_profile_rewrite(session, user_input)
        await self._apply_assistant_role_rewrite(session, user_input)
        
        await _emit("02", "doing")
        user_input_refined = await self.middleware_chain.execute_request_phase(user_input, session)
        
        await _emit("03", "doing")
        kb_engine = self._get_kb_engine()
        await kb_engine.fetch_identities(session)
        await self._refresh_user_context(session)
        await self._refresh_assistant_context(session)
        
        dur_s1 = (time.perf_counter() - start_s1) * 1000
        await _emit("01", "done", time_ms=int(dur_s1 * 0.3))
        await _emit("02", "done", time_ms=int(dur_s1 * 0.4))
        await _emit("03", "done", time_ms=int(dur_s1 * 0.3))

        # --- 第二阶段: 混合召回 (04-05) ---
        start_s2 = time.perf_counter()
        memories = await kb_engine.query(user_input_refined, user_id=session.user_id, session_id=session.session_id)
        dur_s2 = (time.perf_counter() - start_s2) * 1000
        session.context_canvas["rag_context_structured"] = [m.__dict__ if hasattr(m, "__dict__") else m for m in memories]
        query_intent = str(kb_engine.last_latency.get("query_intent") or "semantic")

        await _emit("04", "done", time_ms=int(dur_s2))
        await _emit("05", "done", time_ms=int(dur_s2 * 0.8))

        prompt_memories = [m for m in memories if getattr(m, "in_prompt", False)]
        graph_mem = kb_engine.format_for_prompt([
            m for m in prompt_memories
            if m.source_type == "graph" or (m.graph_validated and m.source_type not in {"episode", "saga"})
        ])
        vec_mem = kb_engine.format_for_prompt([m for m in prompt_memories if m.source_type == "vector" and not m.graph_validated])
        struc_mem = kb_engine.format_for_prompt([m for m in prompt_memories if m.source_type in ["structured", "sql"]])
        plan_mem = kb_engine.format_for_prompt([m for m in prompt_memories if m.source_type == "plan"])
        narrative_mem = kb_engine.format_for_prompt([m for m in prompt_memories if m.source_type in {"episode", "saga"}])

        # --- 第三阶段: 认知组合与核心推理 (06-07) ---
        start_s3 = time.perf_counter()
        await _emit("06", "doing")
        current_time_str = simulated_at or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        persona_prompt = self._build_persona_injection(session)
        assistant_persona_prompt = self._build_assistant_persona_injection(session)
        session.context_canvas["persona_prompt"] = persona_prompt
        conflict_audit = self._format_conflict_audit(session)
        user_profile_text = (
            session.context_canvas.get("user_long_term_profile")
            or session.context_canvas.get("user_profile")
            or self._build_user_profile_fallback(session)
            or "暂无详细描述"
        )

        # Determine the role label for base prompt injection
        current_role = session.context_canvas.get("assistant_current_role") or identity_config.assistant_role
        role_label = "助手"
        if current_role:
            # Common role extraction/mapping
            if "秘书" in current_role: role_label = "秘书"
            elif "助手" in current_role: role_label = "助手"
            elif "\u7ba1\u5bb6" in current_role: role_label = "\u7ba1\u5bb6"
            elif "秘书" not in current_role and "管家" not in current_role:
                role_label = current_role
        
        assistant_base_prompt_final = DEFAULT_BASE_PROMPT.format(
            entity_id=identity_config.assistant_id,
            role_label=role_label
        )
        external_system_prompt_text = str(session.context_canvas.get("external_system_prompt") or "").strip()
        external_system_prompt_block = ""
        if external_system_prompt_text:
            external_system_prompt_block = (
                "[EXTERNAL_SYSTEM_PROMPT]\n"
                "以下内容来自 OpenAI-compatible 调用方的 system/developer message。"
                "调用方应删除身份、角色、记忆控制类内容，仅保留输出格式、情感标签、语音合成等适配要求。\n"
                f"{external_system_prompt_text}"
            )

        prompt = SYSTEM_PROMPT_TEMPLATE.format(
            assistant_name=session.context_canvas.get("assistant_real_name") or identity_config.default_asst_name or "assistant",
            assistant_aliases=", ".join(session.context_canvas.get("assistant_aliases", identity_config.assistant_aliases)),
            assistant_role=current_role,
            assistant_profile=session.context_canvas.get("assistant_prompt_profile") or session.context_canvas.get("assistant_profile") or "",
            assistant_persona_injection=assistant_persona_prompt,
            user_name=session.context_canvas.get("user_real_name") or identity_config.default_user_name or "user",
            user_aliases=", ".join(
                self._sanitize_aliases_for_prompt(
                    session.context_canvas.get("user_aliases", identity_config.user_aliases),
                    session.context_canvas.get("user_real_name") or identity_config.default_user_name or "user",
                )
            ),
            user_profile=user_profile_text,
            conflict_audit=conflict_audit,
            persona_injection=persona_prompt,
            assistant_base_prompt=assistant_base_prompt_final,
            graph_memory=graph_mem,
            vector_memory=vec_mem,
            structured_memory=struc_mem,
            plan_memory=plan_mem,
            narrative_memory=narrative_mem,
            external_system_prompt_block=external_system_prompt_block,
            current_time=current_time_str,
            query_intent=query_intent
        )
        history_preview_lines = []
        for idx, d in enumerate(session.get_recent_history(), start=1):
            role = str(d.get("role", "user")).upper()
            content = str(d.get("content", "")).strip()
            history_preview_lines.append(f"{idx}. [{role}] {content}")
        history_preview = "\n".join(history_preview_lines) if history_preview_lines else "(empty)"
        prompt_audit = (
            "[PROMPT_FULL_INPUT_AUDIT]\n\n"
            "[SYSTEM]\n"
            f"{prompt}\n\n"
            "[HISTORY]\n"
            f"{history_preview}\n\n"
            "[USER_REFINED]\n"
            f"{user_input_refined}"
        )
        dur_s3 = (time.perf_counter() - start_s3) * 1000
        await _emit("06", "done", time_ms=int(dur_s3), prompt=prompt_audit)

        await _emit("07", "doing")
        full_ai_response = ""
        messages = [{"role": "system", "content": prompt}]
        for d in session.get_recent_history():
            messages.append({"role": d.get("role", "user"), "content": d.get("content", "")})
        messages.append({"role": "user", "content": user_input_refined})

        async for chunk in self.bridge.chat_stream(messages):
            full_ai_response += chunk
            yield chunk
        await _emit("07", "done")

        # --- 第四阶段: 记忆沉淀与上下文同步 (08-14) ---
        await _emit("08", "doing")
        assistant_timestamp = None
        if simulated_at:
            try:
                assistant_timestamp = (datetime.fromisoformat(simulated_at) + timedelta(seconds=45)).isoformat()
            except ValueError:
                assistant_timestamp = simulated_at
        await session.async_add_assistant_message(full_ai_response, timestamp=assistant_timestamp)
        
        await _emit("09", "doing") # 知识脱水
        await _emit("10", "doing") # 事实校验
        await _emit("11", "doing") # 存储更新
        await _emit("12", "doing") # 上下文同步
        
        completed_response_steps = set()

        async def _response_audit(step: str, status: str, **kwargs):
            if step == "response_phase" and status == "error":
                for pending_step in ("08", "09", "10", "11", "12"):
                    if pending_step not in completed_response_steps:
                        await _emit(pending_step, "error", time_ms=0, reason=kwargs.get("reason"))
                        completed_response_steps.add(pending_step)
                return
            if status in {"done", "skip", "error"}:
                completed_response_steps.add(step)
            await _emit(step, status, **kwargs)

        await self.middleware_chain.execute_response_phase(
            full_ai_response,
            session,
            audit_callback=_response_audit,
        )
        for step in ("08", "09", "10", "11", "12"):
            if step not in completed_response_steps:
                await _emit(step, "done", time_ms=0)

# 单例工厂
_engine_instance = None
def get_standard_engine() -> ChatEngine:
    global _engine_instance
    if _engine_instance is None:
        _engine_instance = ChatEngine()
        try:
            from memory.identity.resolver import IdentityResolverMiddleware
            from memory.graph.retriever import MemoryRetrieverMiddleware
            from memory.graph.writer import GraphWriterMiddleware
            _engine_instance.register_middleware(IdentityResolverMiddleware())
            _engine_instance.register_middleware(MemoryRetrieverMiddleware())
            _engine_instance.register_middleware(GraphWriterMiddleware())
        except Exception as e:
            logger.error(f"Middleware bootstrap failed: {e}")
    return _engine_instance


def reset_standard_engine():
    global _engine_instance
    _engine_instance = None

