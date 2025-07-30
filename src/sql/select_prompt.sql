SELECT *
FROM prompt_template p
WHERE p.name = %s {% do params.append(name) %};