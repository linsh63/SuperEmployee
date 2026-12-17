"""Authenticated Schedule endpoints for member reviews and private recurring work."""

from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, ConfigDict, Field


class Payload(BaseModel):
    model_config = ConfigDict(extra='forbid')


class ReviewInput(Payload):
    source_id: str = Field(min_length=1,max_length=160)
    statement: str = Field(min_length=1,max_length=600)
    quote: str = Field(min_length=1,max_length=4000)
    subject: str = Field(min_length=1,max_length=160)
    rule_key: str | None = Field(default=None,max_length=160)


class VoteInput(Payload):
    vote: Literal['agree','oppose']
    content_digest: str = Field(min_length=64,max_length=64)
    request_id: str = Field(min_length=1,max_length=160)


def schedule_routes(reviews, writing, current_user, personal=None):
    router = APIRouter()
    Actor = Annotated[dict,Depends(current_user)]

    @router.get('/teams/{team_id}/schedule/reviews')
    def list_reviews(team_id: str, actor: Actor, status: Literal['pending','reviewed']='pending',
                     project_id: str | None=None, limit: int=Query(50,ge=1,le=100),
                     cursor: str | None=Query(None,max_length=2000)):
        return reviews.list(actor,team_id,status=status,project_id=project_id,limit=limit,cursor=cursor)

    @router.post('/teams/{team_id}/schedule/reviews',status_code=201)
    def create_review(team_id: str, body: ReviewInput, actor: Actor):
        claim = body.model_dump(exclude={'source_id'})
        return reviews.create(actor,team_id,body.source_id,claim)

    @router.get('/teams/{team_id}/schedule/notifications')
    def notices(team_id: str, actor: Actor):
        return reviews.notices(actor,team_id)

    @router.get('/schedule/reviews/{review_id}')
    def get_review(review_id: str, actor: Actor):
        return reviews.detail(actor,review_id)

    @router.post('/schedule/reviews/{review_id}/votes')
    def vote(review_id: str, body: VoteInput, actor: Actor):
        return reviews.vote(actor,review_id,vote=body.vote,content_hash=body.content_digest,request_id=body.request_id)

    @router.delete('/schedule/reviews/{review_id}/votes')
    def withdraw_vote(review_id: str, actor: Actor, content_digest: str | None=Query(None,min_length=64,max_length=64)):
        return reviews.withdraw_vote(actor,review_id,content_hash=content_digest)

    @router.post('/schedule/reviews/{review_id}/acknowledgement')
    def acknowledge(review_id: str, actor: Actor):
        return reviews.acknowledge(actor,review_id)

    @router.post('/schedule/reviews/{review_id}/preparation/retry',status_code=202)
    def retry_preparation(review_id: str,actor: Actor):
        return reviews.retry_preparation(actor,review_id)

    @router.post('/schedule/reviews/{review_id}/reconsiderations',status_code=201)
    def reconsider(review_id: str, body: ReviewInput, actor: Actor):
        return reviews.reconsider(actor,review_id,body.source_id,body.model_dump(exclude={'source_id'}))

    @router.post('/sources/{source_id}/writing',status_code=202)
    def submit_source(source_id: str, actor: Actor):
        return writing.submit(actor,source_id)

    @router.get('/sources/{source_id}/writing')
    def writing_status(source_id: str, actor: Actor):
        return writing.status(actor,source_id)

    @router.post('/sources/{source_id}/writing/retry',status_code=202)
    def retry_source(source_id: str, actor: Actor):
        return writing.retry(actor,source_id)

    @router.post('/sources/{source_id}/writing/recheck',status_code=202)
    def recheck_source(source_id: str, actor: Actor):
        return writing.recheck(actor,source_id)

    @router.get('/teams/{team_id}/schedule/writing-windows')
    def list_windows(team_id: str, actor: Actor, status: Literal['failed','running','completed']='failed',
                     project_id: str | None=None,limit: int=Query(50,ge=1,le=100),
                     cursor: str | None=Query(None,max_length=2000)):
        return writing.windows.list(actor,team_id,status=status,project_id=project_id,limit=limit,cursor=cursor)

    @router.get('/schedule/writing-windows/{window_id}')
    def window_detail(window_id: str,actor: Actor):
        return writing.windows.detail(actor,window_id)

    @router.post('/schedule/writing-windows/{window_id}/retry',status_code=202)
    def retry_window(window_id: str,actor: Actor):
        return writing.windows.retry(actor,window_id)

    if personal is not None:
        from .personal_api import personal_routes
        router.include_router(personal_routes(personal,current_user))
    return router
