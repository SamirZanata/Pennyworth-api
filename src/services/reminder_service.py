from datetime import datetime

from sqlalchemy.orm import Session

from src.database import Reminder


class ReminderService:
    def __init__(self, db: Session):
        self.db = db

    def create(self, content: str, remind_at: datetime) -> Reminder:
        row = Reminder(content=content.strip(), remind_at=remind_at, sent=False)
        self.db.add(row)
        self.db.commit()
        self.db.refresh(row)
        return row
