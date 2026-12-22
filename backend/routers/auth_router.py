from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from auth import hash_password, verify_password, create_access_token, get_current_user
from database import get_db
from models import User, ActivityLog
from schemas import RegisterRequest, LoginRequest, AuthResponse, UserOut
from services.sample_loader import load_sample_academic_pack

router = APIRouter(prefix="/api/auth", tags=["Authentication"])


@router.post("/register", response_model=AuthResponse, status_code=status.HTTP_201_CREATED)
def register(req: RegisterRequest, db: Session = Depends(get_db)):
    email = req.email.lower().strip()
    existing = db.query(User).filter(User.email == email).first()
    if existing:
        raise HTTPException(status_code=400, detail="An account with this email already exists.")

    user = User(
        full_name=req.full_name.strip(),
        email=email,
        password_hash=hash_password(req.password),
        institution=(req.institution or "").strip(),
        program=(req.program or "").strip(),
        semester=(req.semester or "").strip(),
        is_demo=False,
    )
    db.add(user)
    db.flush()
    db.add(
        ActivityLog(
            user_id=user.id,
            action_type="account",
            title="Joined EduAI",
            detail="Created a personalised student preparation workspace.",
        )
    )
    db.commit()
    db.refresh(user)

    token = create_access_token(user.id, user.email)
    return AuthResponse(access_token=token, user=UserOut.model_validate(user))


@router.post("/login", response_model=AuthResponse)
def login(req: LoginRequest, db: Session = Depends(get_db)):
    email = req.email.lower().strip()
    user = db.query(User).filter(User.email == email).first()
    if not user or not verify_password(req.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Invalid email or password.")

    token = create_access_token(user.id, user.email)
    return AuthResponse(access_token=token, user=UserOut.model_validate(user))


@router.post("/demo", response_model=AuthResponse)
def demo_login(db: Session = Depends(get_db)):
    """
    One-click demo student account pre-loaded with sample academic syllabus & lecture notes.
    """
    demo_email = "demo.student@eduai.local"
    user = db.query(User).filter(User.email == demo_email).first()
    if not user:
        user = User(
            full_name="Demo Student",
            email=demo_email,
            password_hash=hash_password("eduai-demo-2026"),
            institution="University School of Engineering",
            program="B.Tech Computer Science",
            semester="Semester V",
            is_demo=True,
        )
        db.add(user)
        db.commit()
        db.refresh(user)
        load_sample_academic_pack(db, user.id)
    elif not user.subjects:
        load_sample_academic_pack(db, user.id)

    token = create_access_token(user.id, user.email)
    return AuthResponse(access_token=token, user=UserOut.model_validate(user))


@router.get("/me", response_model=UserOut)
def get_me(current_user: User = Depends(get_current_user)):
    return UserOut.model_validate(current_user)
