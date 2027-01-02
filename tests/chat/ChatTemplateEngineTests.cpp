#include "ChatTest.hpp"
#include "chat/BuiltinTemplates.hpp"
#include "chat/ChatTemplateEngine.hpp"

namespace aila::chat::test {

void run_chat_template_engine_tests() {
    {
        const std::string& tmpl = qwen35_fixed_chat_template();
        AILA_CHAT_EXPECT_TRUE(tmpl.find("qwen3.6-froggeric-v20") != std::string::npos);
        AILA_CHAT_EXPECT_TRUE(tmpl.find("enable_thinking") != std::string::npos);
        AILA_CHAT_EXPECT_TRUE(tmpl.find("<tool_call>") != std::string::npos);
    }

    ChatRequest req;
    ChatMessage sys;
    sys.role = ChatRole::System;
    sys.content.push_back(ChatContentPart::text_part("Be exact."));
    req.messages.push_back(sys);
    ChatMessage user;
    user.role = ChatRole::User;
    user.content.push_back(ChatContentPart::text_part("Hello <|think_off|>"));
    req.messages.push_back(user);

    ChatTool tool;
    tool.name = "search";
    tool.description = "Search";
    tool.parameters_json = R"({"type":"object","properties":{"query":{"type":"string"}}})";
    req.tools.push_back(tool);
    req.template_options.enable_thinking = true;

    ChatTemplateEngine engine;
    ChatTemplateRenderInput input;
    input.template_source = qwen35_fixed_chat_template();
    input.request = &req;
    input.add_generation_prompt = true;
    input.bos_token = "";
    input.eos_token = "<|im_end|>";

    std::string error;
    ChatTemplateRenderOutput output;
    AILA_CHAT_EXPECT_TRUE(engine.render(input, output, &error));
    AILA_CHAT_EXPECT_TRUE(output.text.find("<|im_start|>system") != std::string::npos);
    AILA_CHAT_EXPECT_TRUE(output.text.find("Be exact.") != std::string::npos);
    AILA_CHAT_EXPECT_TRUE(output.text.find("Hello") != std::string::npos);
    AILA_CHAT_EXPECT_TRUE(output.text.find("<|think_off|>") == std::string::npos);
    AILA_CHAT_EXPECT_TRUE(output.text.find("<tools>") != std::string::npos);
    AILA_CHAT_EXPECT_TRUE(output.text.find("\"parameters\": {\"type\": \"object\"") != std::string::npos);
    AILA_CHAT_EXPECT_TRUE(output.text.find("\"parameters\":\"{") == std::string::npos);
    AILA_CHAT_EXPECT_TRUE(output.text.find("<think>") != std::string::npos);

    auto render_template = [&](const std::string& template_source,
                               std::string& out_text,
                               std::string& out_error) -> bool {
        ChatTemplateRenderInput tmpl_input;
        tmpl_input.template_source = template_source;
        tmpl_input.request = &req;
        tmpl_input.add_generation_prompt = false;
        tmpl_input.bos_token = "";
        tmpl_input.eos_token = "";
        ChatTemplateRenderOutput tmpl_output;
        out_text.clear();
        out_error.clear();
        const bool ok = engine.render(tmpl_input, tmpl_output, &out_error);
        if (ok) {
            out_text = tmpl_output.text;
        }
        return ok;
    };

    // split / rsplit empty delimiter rejection and normal behavior
    {
        std::string text;
        std::string err;
        AILA_CHAT_EXPECT_TRUE(!render_template("{{ 'abc'.split('') | join(',') }}", text, err));
        AILA_CHAT_EXPECT_TRUE(err.find("empty") != std::string::npos);

        AILA_CHAT_EXPECT_TRUE(!render_template("{{ 'abc'.split('', 0) | join(',') }}", text, err));
        AILA_CHAT_EXPECT_TRUE(err.find("empty") != std::string::npos);

        AILA_CHAT_EXPECT_TRUE(!render_template("{{ 'abc'.rsplit('') | join(',') }}", text, err));
        AILA_CHAT_EXPECT_TRUE(err.find("empty") != std::string::npos);

        AILA_CHAT_EXPECT_TRUE(!render_template("{{ 'abc'.rsplit('', 0) | join(',') }}", text, err));
        AILA_CHAT_EXPECT_TRUE(err.find("empty") != std::string::npos);

        AILA_CHAT_EXPECT_TRUE(render_template("{{ 'a,b,c'.split(',', 1) | join('|') }}", text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("a|b,c"));

        AILA_CHAT_EXPECT_TRUE(render_template("{{ 'a,b,c'.rsplit(',', 1) | join('|') }}", text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("a,b|c"));
    }

    // replace with empty old_str and normal cases
    {
        std::string text;
        std::string err;
        AILA_CHAT_EXPECT_TRUE(render_template("{{ 'abc'.replace('', '-') }}", text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("-a-b-c-"));

        AILA_CHAT_EXPECT_TRUE(render_template("{{ ''.replace('', '-') }}", text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("-"));

        AILA_CHAT_EXPECT_TRUE(render_template("{{ 'abc'.replace('', '') }}", text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("abc"));

        AILA_CHAT_EXPECT_TRUE(render_template("{{ 'abc'.replace('b', 'BB') }}", text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("aBBc"));
    }

    // divisibleby zero divisor error and INT64_MIN % -1 overflow guard
    {
        std::string text;
        std::string err;
        AILA_CHAT_EXPECT_TRUE(!render_template("{{ 10 is divisibleby(0) }}", text, err));
        AILA_CHAT_EXPECT_TRUE(err.find("zero") != std::string::npos);

        AILA_CHAT_EXPECT_TRUE(render_template("{{ (-9223372036854775807 - 1) is divisibleby(-1) }}", text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("True"));

        AILA_CHAT_EXPECT_TRUE(render_template("{{ 12 is divisibleby(3) }}:{{ 12 is divisibleby(5) }}", text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("True:False"));
    }

    // indent with negative, zero, and positive widths
    {
        std::string text;
        std::string err;
        AILA_CHAT_EXPECT_TRUE(render_template("{{ 'a\nb' | indent(-4) }}", text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("a\nb"));

        AILA_CHAT_EXPECT_TRUE(render_template("{{ 'a\nb' | indent(-4, true) }}", text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("a\nb"));

        AILA_CHAT_EXPECT_TRUE(render_template("{{ 'a\nb' | indent(0) }}", text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("a\nb"));

        AILA_CHAT_EXPECT_TRUE(render_template("{{ 'a\nb' | indent(2) }}", text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("a\n  b"));

        AILA_CHAT_EXPECT_TRUE(render_template("{{ 'a\nb' | indent(2, true) }}", text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("  a\n  b"));
    }

    // string and array slice: 1/2/3-arg method calls and negative/positive step subscript slicing
    {
        std::string text;
        std::string err;

        // String method calls (1, 2, 3 arguments)
        AILA_CHAT_EXPECT_TRUE(render_template("{{ 'abcde'.slice(3) }}", text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("abc"));

        AILA_CHAT_EXPECT_TRUE(render_template("{{ 'abcde'.slice(1, 4) }}", text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("bcd"));

        AILA_CHAT_EXPECT_TRUE(render_template("{{ 'abcde'.slice(0, 5, 2) }}", text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("ace"));

        AILA_CHAT_EXPECT_TRUE(render_template("{{ 'abcde'.slice(4, 1, -1) }}", text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("edc"));

        AILA_CHAT_EXPECT_TRUE(render_template("{{ 'abcde'.slice(none, none, -1) }}", text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("edcba"));

        // String subscript slicing with omitted and explicit bounds
        AILA_CHAT_EXPECT_TRUE(render_template("{{ 'abcde'[::-1] }}", text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("edcba"));

        AILA_CHAT_EXPECT_TRUE(render_template("{{ 'abcde'[3:1:-1] }}", text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("dc"));

        AILA_CHAT_EXPECT_TRUE(render_template("{{ 'abcde'[3::-1] }}", text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("dcba"));

        AILA_CHAT_EXPECT_TRUE(render_template("{{ 'abcde'[:1:-1] }}", text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("edc"));

        AILA_CHAT_EXPECT_TRUE(render_template("{{ 'abcde'[0:5:-1] }}", text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string(""));

        AILA_CHAT_EXPECT_TRUE(render_template("{{ 'abcde'[-1:-4:-1] }}", text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("edc"));

        AILA_CHAT_EXPECT_TRUE(render_template("{{ ''[::-1] }}", text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string(""));

        AILA_CHAT_EXPECT_TRUE(!render_template("{{ 'abcde'[::0] }}", text, err));
        AILA_CHAT_EXPECT_TRUE(err.find("zero") != std::string::npos);

        // Array method calls (1, 2, 3 arguments)
        AILA_CHAT_EXPECT_TRUE(render_template("{% set a = ['a', 'b', 'c', 'd', 'e'] %}{{ a.slice(3) | join('') }}", text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("abc"));

        AILA_CHAT_EXPECT_TRUE(render_template("{% set a = ['a', 'b', 'c', 'd', 'e'] %}{{ a.slice(1, 4) | join('') }}", text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("bcd"));

        AILA_CHAT_EXPECT_TRUE(render_template("{% set a = ['a', 'b', 'c', 'd', 'e'] %}{{ a.slice(4, 1, -1) | join('') }}", text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("edc"));

        // Array subscript slicing with omitted and explicit bounds
        AILA_CHAT_EXPECT_TRUE(render_template("{% set a = ['a', 'b', 'c', 'd', 'e'] %}{{ a[::-1] | join('') }}", text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("edcba"));

        AILA_CHAT_EXPECT_TRUE(render_template("{% set a = ['a', 'b', 'c', 'd', 'e'] %}{{ a[3:1:-1] | join('') }}", text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("dc"));

        AILA_CHAT_EXPECT_TRUE(render_template("{% set a = ['a', 'b', 'c', 'd', 'e'] %}{{ a[3::-1] | join('') }}", text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("dcba"));

        AILA_CHAT_EXPECT_TRUE(render_template("{% set a = ['a', 'b', 'c', 'd', 'e'] %}{{ a[:1:-1] | join('') }}", text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("edc"));

        AILA_CHAT_EXPECT_TRUE(render_template("{% set a = ['a', 'b', 'c', 'd', 'e'] %}{{ a[0:5:-1] | join('') }}", text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string(""));

        AILA_CHAT_EXPECT_TRUE(render_template("{% set a = ['a', 'b', 'c', 'd', 'e'] %}{{ a[1:4] | join('') }}", text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("bcd"));

        AILA_CHAT_EXPECT_TRUE(!render_template("{% set a = ['a', 'b', 'c'] %}{{ a[::0] | join('') }}", text, err));
        AILA_CHAT_EXPECT_TRUE(err.find("zero") != std::string::npos);
    }

    // lexical scope chaining: loop variable shadowing and inner set isolation
    {
        std::string text;
        std::string err;
        AILA_CHAT_EXPECT_TRUE(render_template(
            "{% set x = 'outer' %}{% set y = 'keep' %}"
            "{% for x in ['a', 'b'] %}{% set y = x %}{{ x }}:{{ y }}|{% endfor %}"
            "{{ x }}:{{ y }}",
            text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("a:a|b:b|outer:keep"));

        // Nested loop shadowing of loop variable and `loop` object
        AILA_CHAT_EXPECT_TRUE(render_template(
            "{% set item = 'root' %}"
            "{% for item in ['A', 'B'] %}"
            "{{ loop.index }}:{{ item }}("
            "{% for item in [1, 2] %}{{ loop.index }}:{{ item }}{% if not loop.last %},{% endif %}{% endfor %}"
            ")={{ item }}|{% endfor %}{{ item }}",
            text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("1:A(1:1,2:2)=A|2:B(1:1,2:2)=B|root"));
    }

    // namespace mutations inside loops and macros
    {
        std::string text;
        std::string err;
        AILA_CHAT_EXPECT_TRUE(render_template(
            "{% set ns = namespace(sum=0, last='') %}"
            "{% for v in [1, 2, 3, 4] %}"
            "{% set ns.sum = ns.sum + v %}"
            "{% set ns.last = v | string %}"
            "{% endfor %}"
            "{{ ns.sum }}:{{ ns.last }}",
            text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("10:4"));

        AILA_CHAT_EXPECT_TRUE(render_template(
            "{% set ns = namespace(log='') %}"
            "{% macro record(tag, val) %}"
            "{% set ns.log = ns.log + tag + '=' + (val | string) + ';' %}"
            "{% endmacro %}"
            "{% for i in [1, 2, 3] %}{{ record('k', i) }}{% endfor %}"
            "{{ ns.log }}",
            text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("k=1;k=2;k=3;"));
    }

    // filtered `for ... if` loops
    {
        std::string text;
        std::string err;
        AILA_CHAT_EXPECT_TRUE(render_template(
            "{% set x = 'outer' %}"
            "{% for x in [1, 2, 3, 4, 5, 6] if x % 2 == 0 %}"
            "{{ loop.index }}/{{ loop.length }}:{{ x }}{% if not loop.last %},{% endif %}"
            "{% endfor %}|{{ x }}",
            text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("1/3:2,2/3:4,3/3:6|outer"));

        // Filtered loop where no item matches falls through to else block
        AILA_CHAT_EXPECT_TRUE(render_template(
            "{% for x in [1, 3, 5] if x % 2 == 0 %}{{ x }}{% else %}empty{% endfor %}",
            text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("empty"));
    }

    // recursive macros with isolated per-frame parameters and local bindings
    {
        std::string text;
        std::string err;
        AILA_CHAT_EXPECT_TRUE(render_template(
            "{% macro countdown(n) %}"
            "{% set local = n * 10 %}"
            "{% if n > 0 %}{{ n }}({{ local }}){% if n > 1 %}-{{ countdown(n - 1) }}{% endif %}:{{ local }}{% endif %}"
            "{% endmacro %}"
            "{{ countdown(3) }}",
            text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("3(30)-2(20)-1(10):10:20:30"));
    }

    // object key updates preserving insertion order
    {
        std::string text;
        std::string err;
        AILA_CHAT_EXPECT_TRUE(render_template(
            "{% set ns = namespace(a=1, b=2, c=3) %}"
            "{% set ns.b = 20 %}"
            "{% set ns.a = 10 %}"
            "{% set ns.d = 40 %}"
            "{% for k, v in ns.items() %}{{ k }}={{ v }}{% if not loop.last %},{% endif %}{% endfor %}"
            "|{{ ns.a }},{{ ns['b'] }},{{ ns.c }},{{ ns.d }}",
            text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("a=10,b=20,c=3,d=40|10,20,3,40"));

        // Duplicate keys in object literal preserve first-insertion position
        AILA_CHAT_EXPECT_TRUE(render_template(
            "{% set d = {'first': 1, 'second': 2, 'first': 99, 'third': 3} %}"
            "{% for k, v in d.items() %}{{ k }}={{ v }}{% if not loop.last %},{% endif %}{% endfor %}"
            "|{{ d.first }}:{{ d['first'] }}",
            text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("first=99,second=2,third=3|99:99"));
    }

    // dictsort followed by key lookups (verifies rebuilt index)
    {
        std::string text;
        std::string err;
        AILA_CHAT_EXPECT_TRUE(render_template(
            "{% set d = {'c': 3, 'a': 1, 'b': 2} %}"
            "{% set s = d | dictsort %}"
            "{% for k, v in s.items() %}{{ k }}={{ v }}{% if not loop.last %},{% endif %}{% endfor %}"
            "|a={{ s['a'] }},b={{ s.b }},c={{ s['c'] }}|{{ 'b' in s }}:{{ 'z' in s }}",
            text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("a=1,b=2,c=3|a=1,b=2,c=3|True:False"));

        AILA_CHAT_EXPECT_TRUE(render_template(
            "{% set d = {'x': 10, 'y': 30, 'z': 20} %}"
            "{% set s = d | dictsort(false, 'value', true) %}"
            "{% for k, v in s.items() %}{{ k }}={{ v }}{% if not loop.last %},{% endif %}{% endfor %}"
            "|x={{ s.x }},y={{ s['y'] }},z={{ s.get('z') }}",
            text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("y=30,z=20,x=10|x=10,y=30,z=20"));
    }

    // mixed string and integer object keys (including dictsort + membership + updates)
    {
        std::string text;
        std::string err;
        AILA_CHAT_EXPECT_TRUE(render_template(
            "{% set d = {1: 'int_one', '1': 'str_one', 2: 'int_two', 'a': 'alpha'} %}"
            "{{ d[1] }}|{{ d['1'] }}|{{ d[2] }}|{{ d.a }}|"
            "{{ 1 in d }}:{{ '1' in d }}:{{ 3 in d }}:{{ 'b' in d }}",
            text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("int_one|str_one|int_two|alpha|True:True:False:False"));

        // Numeric equivalence (1 == True) stays distinct from string '1'
        AILA_CHAT_EXPECT_TRUE(render_template(
            "{% set d = {1: 'orig', '1': 'str_one', True: 'updated'} %}"
            "{{ d[1] }}|{{ d[True] }}|{{ d['1'] }}|len={{ d | length }}",
            text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("updated|updated|str_one|len=2"));

        // Multi-part string key matches single-part string key
        AILA_CHAT_EXPECT_TRUE(render_template(
            "{% set d = {'hello_world': 42} %}"
            "{% set k = 'hello' + '_' + 'world' %}"
            "{{ d[k] }}:{{ k in d }}:{{ d.get(k) }}",
            text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("42:True:42"));
    }

    // ChatTemplateOptions.reasoning_effort must reach the Jinja context, and
    // an unset or empty option must stay undefined so template defaults apply.
    {
        ChatRequest effort_req;
        effort_req.template_options.reasoning_effort = "low";
        ChatTemplateRenderInput effort_input;
        effort_input.template_source =
            "{{- reasoning_effort | default('xhigh', true) -}}";
        effort_input.request = &effort_req;
        std::string effort_error;
        ChatTemplateRenderOutput effort_output;
        AILA_CHAT_EXPECT_TRUE(engine.render(effort_input, effort_output, &effort_error));
        AILA_CHAT_EXPECT_EQ(effort_output.text, std::string("low"));

        effort_req.template_options.reasoning_effort.reset();
        effort_output = ChatTemplateRenderOutput{};
        AILA_CHAT_EXPECT_TRUE(engine.render(effort_input, effort_output, &effort_error));
        AILA_CHAT_EXPECT_EQ(effort_output.text, std::string("xhigh"));

        ChatRequest empty_effort;
        empty_effort.template_options.reasoning_effort = "";
        effort_input.request = &empty_effort;
        effort_output = ChatTemplateRenderOutput{};
        AILA_CHAT_EXPECT_TRUE(engine.render(effort_input, effort_output, &effort_error));
        AILA_CHAT_EXPECT_EQ(effort_output.text, std::string("xhigh"));
    }

    // Native `is [not] sameas false` and `unique(case_sensitive=true)` coverage.
    {
        ChatRequest compat_req;
        ChatTemplateRenderInput compat_input;
        compat_input.template_source =
            "{%- set deferred = none -%}"
            "{%- set flag = false -%}"
            "{%- if deferred is not sameas false -%}A{%- endif -%}"
            "{%- if deferred is sameas false -%}B{%- endif -%}"
            "{%- if flag is sameas false -%}C{%- endif -%}"
            "{%- if flag is not sameas false -%}D{%- endif -%}"
            "{%- if nothing_here is not sameas false -%}E{%- endif -%}"
            "{%- if nothing_here is sameas false -%}F{%- endif -%}"
            "{%- if 1 is sameas true -%}G{%- endif -%}"
            "{%- for name in ['search', 'read', 'search', 'Read'] | unique(case_sensitive=true) | sort(case_sensitive=true) -%}"
            "{{- name -}},"
            "{%- endfor -%}"
            "|"
            "{%- for name in ['Search', 'search', 'read'] | unique | sort -%}"
            "{{- name -}},"
            "{%- endfor -%}";
        compat_input.request = &compat_req;
        std::string compat_error;
        ChatTemplateRenderOutput compat_output;
        AILA_CHAT_EXPECT_TRUE(engine.render(compat_input, compat_output, &compat_error));
        AILA_CHAT_EXPECT_EQ(compat_output.text, std::string("ACERead,read,search,|Search,read,"));
    }
}

} // namespace aila::chat::test

void run_chat_template_engine_tests() {
    aila::chat::test::run_chat_template_engine_tests();
}
