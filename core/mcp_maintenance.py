"""Contrats MCP métier; l'approbation humaine n'est pas un outil MCP."""
from typing import Annotated, Literal
import anyio
from mcp import MCPError
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import BaseModel, ConfigDict, StringConstraints, ValidationError
from core import maintenance
from core.security.mcp_http import document_principal

Identifier = Annotated[str, StringConstraints(min_length=1,max_length=80,pattern=r'^[A-Za-z0-9_.:-]+$')]

class Equipment(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    equipment_id: Identifier

class Prepare(Equipment):
    description: Annotated[str, StringConstraints(strip_whitespace=True,min_length=1,max_length=1000)]
    request_id: Identifier

class Create(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    draft_id: Identifier

class DraftResult(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    draft_id: Identifier
    equipment_id: Identifier
    description: str
    expires_at: int
    state: Literal['pending', 'approved', 'refused', 'created']

class TicketResult(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    ticket_id: Identifier
    equipment_id: Identifier
    status: Literal['open', 'closed']
    created_at: int

class HistoryItem(TicketResult):
    description: str

class HistoryResult(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    equipment_id: Identifier
    items: list[HistoryItem]
    limit: int

RESULT_TYPES = {
    'get_equipment_history': HistoryResult,
    'get_open_tickets': HistoryResult,
    'prepare_ticket': DraftResult,
    'create_ticket': TicketResult,
}

SPECS = {
    'get_equipment_history': (Equipment, 'Historique des tickets SAN du compte pour cet équipement.'),
    'get_open_tickets': (Equipment, 'Tickets ouverts du compte pour cet équipement.'),
    'prepare_ticket': (Prepare, 'Préparer un brouillon; ne crée pas de ticket.'),
    'create_ticket': (Create, 'Créer uniquement un ticket préalablement validé par un humain; rejeu idempotent.'),
}

async def validate_maintenance_call(ctx, call_next):
    if ctx.method == 'tools/call' and isinstance(ctx.params, dict):
        name = ctx.params.get('name')
        if isinstance(name,str) and name in SPECS:
            args = ctx.params.get('arguments')
            try:
                if not isinstance(args,dict) or set(args) != {'request'}:
                    raise ValueError
                SPECS[name][0].model_validate(args['request'])
            except (ValidationError, ValueError):
                raise MCPError(-32602,'invalid_arguments') from None
    return await call_next(ctx)


def register_maintenance(server):
    def handler(name,schema):
        def execute(request):
            try:
                return getattr(maintenance,name)(document_principal(), **request.model_dump())
            except maintenance.MaintenanceError as error:
                raise ToolError(str(error)) from None
            except Exception:
                raise ToolError('maintenance_unavailable') from None
        result_type = RESULT_TYPES[name]
        async def call(request):
            raw = await anyio.to_thread.run_sync(execute,request)
            try:
                return result_type.model_validate(raw)
            except ValidationError:
                raise ToolError('maintenance_unavailable') from None
        # Même contrat de sortie Pydantic que les outils documentaires.
        call.__annotations__['request'] = schema
        call.__annotations__['return'] = result_type
        return call
    for name,(schema,description) in SPECS.items():
        server.add_tool(handler(name,schema),name=name,description=description,
                        annotations=ToolAnnotations(readOnlyHint=name.startswith('get_'), destructiveHint=False, idempotentHint=True, openWorldHint=False))
